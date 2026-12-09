"""Phase 1 CLI entry point (single-cue Colored MNIST).

Examples (run from the repo root; any OS; device chosen automatically, or --device cuda|mps|cpu):
  python -m sae_debias.phase1.cli run --budget 16 --seed 0     # Track 1, fixed budget
  python -m sae_debias.phase1.cli stop --seed 0                # Track 1, stopping rules
  python -m sae_debias.phase1.cli track2 --seed 0 --recalibrate  # Track 2 + Track 2 baselines
  python -m sae_debias.phase1.cli jtt --seed 0                 # JTT reference (all tracks)
  python -m sae_debias.phase1.cli sweep --seeds 0-7            # all of the above, all seeds
  python -m sae_debias.phase1.cli summarize --runs-dir runs    # report: runs/summary.md + CSV
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.utils.data import DataLoader
import typer

from sae_debias.baselines.all_tracks.jtt import jtt as run_jtt
from sae_debias.baselines.track2.afr import afr_sweep, install_afr
from sae_debias.baselines.track2.dfr import dfr as run_dfr
from sae_debias.baselines.track2.leace import apply_leace
from sae_debias.baselines.track2.neurontune import neurontune as run_neurontune
from sae_debias.core.device import DEVICE_CHOICES, environment_info, pick_device
from sae_debias.core.eval import evaluate_model
from sae_debias.core.protocol import set_seed
from sae_debias.core.stopping import DEFAULT_TOL, RULES, budget_steps, split_cal_dataset
from sae_debias.datasets import DATASETS
from sae_debias.models.cnn import ShortcutCNN, hidden_activations
from sae_debias.models.sae import train_topk_sae
from sae_debias.models.train import train_erm
from sae_debias.track1.pruning import (
    SCORERS,
    # dcwp_pruning,  # disabled; see STOP_METHODS
    magnitude_pruning,
    mistake_gradient_pruning,
    sae_guided_pruning,
)
from sae_debias.track1.stopping import (
    iterative_prune_with_stopping,
    prune_along_ranking,
    ranking_from_scores,
)
from sae_debias.track1.units import apply_pruned, describe, parse_layers, total_units
from sae_debias.core.groups import true_conflict_from_groups
from sae_debias.track2.dfr_inferred import dfr_inferred as run_dfr_inferred
from sae_debias.track2.directions import FINDERS
from sae_debias.track2.projection import RankEditor, project_with_stopping

app = typer.Typer(help="Phase 1 Colored MNIST experiments (Track 1 and Track 2)")

STOP_METHODS = (
    "sae_guided",
    "oneshot_gradient",
    "iterative_gradient",
    # "dcwp",  # Disabled for now: our DCWP is a neuron-level placeholder, and even oracle
    #          # color-selective neuron pruning caps near the random control. Re-enable once a
    #          # faithful (weight-level) DCWP from Park et al. is implemented.
    "magnitude",
    "random",
)
_RANDOM_SEED_OFFSET = 4000   # random-ranking control; distinct from data/split offsets

# Track 2 METHODS: label-free direction finders + a random-direction control (sae_debias.track2).
TRACK2_METHODS = ("sae", "mistake_pca", "mean_diff", "random")
# Track 2 BASELINES (sae_debias.baselines.track2), each tagged with what supervision it uses:
#   afr             official AFR: group labels for model selection only
#   afr_label_free  our label-free AFR variant (same training, label-free selection)
#   neurontune      official NeuronTune: label-free (SFit selection)
#   dfr             official DFR(Val): group-balanced fits -> reference row
#   leace_oracle    official LEACE on color labels -> concept oracle
TRACK2_BASELINES = {
    "afr": "group_labels_for_selection",
    "afr_label_free": "label_free",
    "neurontune": "label_free",
    "dfr": "group_labels_reference",
    "leace_oracle": "concept_labels_oracle",
}
# Track 2 HEAD-RETRAINING methods (ours, sae_debias.track2.dfr_inferred): DFR on label-free pseudo-groups.
#   dfr_inferred         pseudo-groups from the SAE: within-class kNN outliers in SAE code space
#   dfr_inferred_vote    ablation: SAE attribution voting (first version; too few mistakes to rank latents)
#   dfr_inferred_errors  ablation: pseudo-groups = ERM right vs wrong (no SAE, JTT-style)
#   dfr_oracle_coarse    reference: same procedure on the TRUE aligned/conflicting split (group labels)
TRACK2_HEAD_METHODS = {
    "dfr_inferred": "sae_knn",
    "dfr_inferred_vote": "sae",
    "dfr_inferred_errors": "erm_errors",
    "dfr_oracle_coarse": "oracle",
}
TRACK2_ALL = TRACK2_METHODS + tuple(TRACK2_HEAD_METHODS) + tuple(TRACK2_BASELINES)


@app.callback()
def main() -> None:
    """Phase 1 Colored MNIST experiment commands."""


def _load_data(dataset: str, seed: int, data_dir: str, train_corr: float, noise_std: float,
               cal_size: int, severity: int):
    """Build (train, cal, test) for --dataset (see sae_debias.datasets) and a run-log description."""
    if dataset not in DATASETS:
        raise typer.BadParameter(f"--dataset must be one of {list(DATASETS)}, got {dataset!r}")
    mod = DATASETS[dataset]
    train_set, cal_set, test_set = mod.load(
        data_dir, seed, cal_size=cal_size, train_corr=train_corr, noise_std=noise_std, severity=severity)
    data_info = {"dataset": dataset, "name": mod.NAME, "n_classes": mod.NUM_CLASSES, "n_attr": mod.N_ATTR,
                 "train_corr": train_corr, "conflict_ratio": round(1 - train_corr, 6), "test_corr": 0.10,
                 "severity": severity, "noise_std": noise_std, "cal_size": cal_size,
                 "fingerprint": mod.data_fingerprint(train_set, cal_set, test_set)}
    return train_set, cal_set, test_set, data_info


def _setup(seed, epochs, lr, sae_latent_dim, sae_k, sae_epochs,
           train_corr, noise_std, cal_size, data_dir, device: str = "auto",
           sae_recipe: str = "topk_auxk", sae_examples: int = 0,
           severity: int = 4, dataset: str = "colored_mnist") -> SimpleNamespace:
    """Shared by `run`, `stop` and `track2`: build data, train the ERM CNN, train the SAE.

    The SAE is trained on hidden activations of the training split: all of them by default
    (sae_examples=0), or the first `sae_examples` (the original setup used 10,240).
    """
    set_seed(seed)
    device = pick_device(device)

    train_set, cal_set, test_set, data_info = _load_data(
        dataset, seed, data_dir, train_corr, noise_std, cal_size, severity)
    n_classes = data_info["n_classes"]
    # Data lives in memory, so no loader needs worker processes (num_workers=0 gives the same
    # batches as 2 workers and avoids slow process start-up on Windows/macOS).
    train_loader = DataLoader(train_set, batch_size=128, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_set, batch_size=256, shuffle=False, num_workers=0)

    model, train_info = train_erm(ShortcutCNN(num_classes=n_classes), train_loader,
                                  epochs=epochs, lr=lr, device=device)
    baseline = evaluate_model(model, test_loader, device=device)

    sae_loader = DataLoader(train_set, batch_size=256, shuffle=False, num_workers=0)
    max_batches = -(-sae_examples // 256) if sae_examples > 0 else None
    activations, _, _ = hidden_activations(model, sae_loader, device=device, max_batches=max_batches)
    sae, sae_info = train_topk_sae(
        activations,
        latent_dim=sae_latent_dim,
        k=sae_k,
        epochs=sae_epochs,
        lr=1e-3,
        seed=seed,
        device=device,
        recipe=sae_recipe,
    )

    return SimpleNamespace(
        device=device,
        train_set=train_set,
        cal_set=cal_set,
        test_set=test_set,
        test_loader=test_loader,
        model=model,
        train_info=train_info,
        baseline=baseline,
        sae=sae,
        sae_info={"latent_dim": sae_latent_dim, "k": sae_k, "epochs": sae_epochs, "lr": 1e-3,
                  "recipe": sae_info["recipe"], "n_train_activations": sae_info["n_train_activations"],
                  "health": sae_info["health"], "history": sae_info["history"]},
        data_info=data_info,
        n_classes=n_classes,
        n_attr=data_info["n_attr"],
        env=environment_info(device),
    )


def _fresh_copy(ctx: SimpleNamespace) -> ShortcutCNN:
    candidate = ShortcutCNN(num_classes=ctx.n_classes)
    candidate.load_state_dict(ctx.model.state_dict())
    return candidate.to(ctx.device)


def _parse_list(value: str, allowed, what: str) -> list[str]:
    items = [v.strip() for v in value.split(",") if v.strip()]
    bad = [v for v in items if v not in allowed]
    if bad or not items:
        raise typer.BadParameter(f"unknown {what} {bad}; choose from {list(allowed)}")
    return items


@app.command("run")
def run(
    budget: int = 16,
    seed: int = 0,
    epochs: int = 20,
    lr: float = 1e-3,
    sae_latent_dim: int = 512,
    sae_k: int = 16,
    sae_epochs: int = 30,
    sae_recipe: str = "topk_auxk",
    sae_examples: int = 0,
    sae_rule: str = "attribution",
    train_corr: float = 0.98,
    noise_std: float = 0.0,
    cal_size: int = 10_000,
    dataset: str = "colored_mnist",
    color_severity: int = 4,
    data_dir: str = "./data",
    out_dir: str = "./runs",
    device: str = "auto",
) -> None:
    """Fixed-budget Track 1 pruning: every method prunes exactly `budget` neurons."""
    ctx = _setup(seed, epochs, lr, sae_latent_dim, sae_k, sae_epochs,
                 train_corr, noise_std, cal_size, data_dir, device,
                 sae_recipe=sae_recipe, sae_examples=sae_examples,
                 severity=color_severity, dataset=dataset)
    device = ctx.device
    cal_loader = DataLoader(ctx.cal_set, batch_size=256, shuffle=False, num_workers=0)
    sae = ctx.sae

    methods = {
        "sae_guided": lambda m: sae_guided_pruning(m, cal_loader, budget, sae=sae, device=device, rule=sae_rule),
        "oneshot_gradient": lambda m: mistake_gradient_pruning(m, cal_loader, budget, device=device),
        "iterative_gradient": lambda m: mistake_gradient_pruning(m, cal_loader, budget, device=device, iterative=True, step_size=4),
        # "dcwp": lambda m: dcwp_pruning(m, cal_loader, budget, device=device),  # disabled; see STOP_METHODS
        "magnitude": lambda m: magnitude_pruning(m, cal_loader, budget, device=device),
    }

    records = []
    for name, edit in methods.items():
        candidate = _fresh_copy(ctx)
        result = edit(candidate)
        metrics = evaluate_model(candidate, ctx.test_loader, device=device,
                                 baseline_clean_acc=ctx.baseline["overall_acc"])
        record = {"method": name, "budget": budget, "seed": seed,
                  "meta": result["meta"], **metrics}
        if "extra" in result:
            record["extra"] = result["extra"]
        records.append(record)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    record = {
        "seed": seed,
        "device": device,
        "env": ctx.env,
        "budget": budget,
        "baseline": ctx.baseline,
        "train_info": ctx.train_info,
        "sae_info": ctx.sae_info,
        "methods": records,
        "data": ctx.data_info,
        "split_sizes": {"train": len(ctx.train_set),
                        "cal": len(ctx.cal_set),
                        "test": len(ctx.test_set)},
    }
    log_file = out_path / f"track1_seed{seed}_budget{budget}.json"
    log_file.write_text(json.dumps(record, indent=2), encoding="utf-8")
    typer.echo(f"Saved {log_file}")


@app.command("stop")
def stop(
    seed: int = 0,
    rules: str = ",".join(RULES),
    methods: str = ",".join(STOP_METHODS),
    prune_layers: str = "conv1,conv2,hidden",
    layer_controls: bool = True,
    step_size: int = 4,
    max_budget: int = 64,
    patience: int = 2,
    epochs: int = 20,
    lr: float = 1e-3,
    sae_latent_dim: int = 512,
    sae_k: int = 16,
    sae_epochs: int = 30,
    sae_recipe: str = "topk_auxk",
    sae_examples: int = 0,
    sae_rule: str = "attribution",
    train_corr: float = 0.98,
    noise_std: float = 0.0,
    cal_size: int = 10_000,
    dataset: str = "colored_mnist",
    color_severity: int = 4,
    data_dir: str = "./data",
    out_dir: str = "./runs",
    device: str = "auto",
) -> None:
    """Label-free stopping rules for Track 1 pruning.

    Cal is split into a score half (ranks neurons) and a stop half (judges the
    rules). Each method x rule is evaluated on test at the k where the rule
    stopped. A test-set sweep over every k is also logged per method; its best
    k ("oracle") uses test group labels and is a reference only, never used to
    choose anything. "random" is a random-ranking control.

    Units: --prune-layers picks which layers' units compete in ONE global ranking (conv1
    channels, conv2 channels, hidden neurons; default all three). Mistake-gradient scores are
    first-order estimates of the change in mistake loss, comparable across layers; SAE guidance
    only scores hidden neurons. With several layers and --layer-controls (default), the
    one-shot gradient is also run inside each single layer ("oneshot_gradient@conv1", ...)
    so global pooling can be compared with single-layer pruning; the log records how many
    units each method prunes from each layer.
    """
    rule_list = _parse_list(rules, RULES, "rules")
    method_list = _parse_list(methods, STOP_METHODS, "methods")
    try:
        layers = parse_layers(prune_layers)
    except ValueError as e:
        raise typer.BadParameter(str(e))
    jobs = [(name, name, layers) for name in method_list]
    if layer_controls and len(layers) > 1:
        # per-layer rows: the same scorer restricted to one layer, each with a random-in-layer control
        for base in ("oneshot_gradient", "random"):
            if base in method_list:
                jobs += [(f"{base}@{layer}", base, (layer,)) for layer in layers]

    ctx = _setup(seed, epochs, lr, sae_latent_dim, sae_k, sae_epochs,
                 train_corr, noise_std, cal_size, data_dir, device,
                 sae_recipe=sae_recipe, sae_examples=sae_examples,
                 severity=color_severity, dataset=dataset)
    device = ctx.device
    score_loader, stop_loader = split_cal_dataset(ctx.cal_set, seed=seed)
    base_acc = ctx.baseline["overall_acc"]

    summaries, results = [], []
    for name, base_name, lys in jobs:
        settings = dict(step_size=step_size, max_budget=max_budget, patience=patience, device=device, layers=lys)
        n_units = total_units(ctx.model, lys)
        # 1. Fixed pruning order (best first) for this method, scored on the score half.
        iterative_fixed = None
        scores = None
        if base_name == "iterative_gradient":
            iterative_fixed = iterative_prune_with_stopping(
                _fresh_copy(ctx), score_loader, stop_loader, "fixed", **settings)
            order = iterative_fixed["extra"]["pruned_indices"]   # pick order; prefixes = pruned sets
            n_eligible = n_units
        else:
            if base_name == "random":
                gen = torch.Generator().manual_seed(seed + _RANDOM_SEED_OFFSET)
                scores = torch.rand(n_units, generator=gen)
            else:
                scores = SCORERS[base_name](_fresh_copy(ctx), score_loader, device, sae=ctx.sae,
                                            rule=sae_rule, layers=lys)
            order = ranking_from_scores(scores)
            n_eligible = int(torch.isfinite(scores).sum())        # SAE guidance never picks conv units
        ks = [0] + budget_steps(step_size, max_budget, n_eligible)

        # 2. Test sweep over every budget k (reference only: uses test group labels).
        sweep_model = _fresh_copy(ctx)
        sweep = []
        for k in ks:
            apply_pruned(sweep_model, order[:k], lys)
            m = evaluate_model(sweep_model, ctx.test_loader, device=device, baseline_clean_acc=base_acc)
            sweep.append({"k": k, "overall_acc": m["overall_acc"], "wga": m["wga"],
                          "group_accs": m["group_accs"], "clean_acc_drop": m["clean_acc_drop"],
                          "pruned_per_layer": describe(sweep_model, order[:k], lys)["pruned_per_layer"]})
        oracle = max(sweep, key=lambda r: r["wga"])
        summaries.append({
            "method": name,
            "layers": list(lys),
            "order": list(order),
            "test_sweep": sweep,
            "oracle_k": oracle["k"],
            "oracle_wga": oracle["wga"],
            "oracle_note": "Best k by TEST worst-group accuracy (uses group labels). Reference only.",
        })

        # 3. Each stopping rule, judged on the stop half only.
        for rule in rule_list:
            if base_name == "iterative_gradient":
                if rule == "fixed":
                    res = iterative_fixed
                else:
                    res = iterative_prune_with_stopping(
                        _fresh_copy(ctx), score_loader, stop_loader, rule, **settings)
            else:
                res = prune_along_ranking(_fresh_copy(ctx), scores, stop_loader, rule,
                                          method_name=name, **settings)
            metrics = evaluate_model(res["model"], ctx.test_loader, device=device,
                                     baseline_clean_acc=base_acc)
            results.append({
                "method": name,
                "rule": rule,
                "seed": seed,
                "stopped_k": res["budget_used"],
                "rule_fired": res["extra"]["rule_fired"],
                "meta": res["meta"],
                "trajectory": res["extra"]["trajectory"],
                "pruned_indices": res["extra"]["pruned_indices"],
                "layers": list(lys),
                "pruned_per_layer": res["extra"]["pruned_per_layer"],
                "pruned_units": res["extra"]["pruned_units"],
                **metrics,
            })

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    record = {
        "seed": seed,
        "device": device,
        "env": ctx.env,
        "baseline": ctx.baseline,
        "train_info": ctx.train_info,
        "sae_info": ctx.sae_info,
        "data": ctx.data_info,
        "split_sizes": {"train": len(ctx.train_set), "cal": len(ctx.cal_set),
                        "score": len(score_loader.dataset), "stop": len(stop_loader.dataset),
                        "test": len(ctx.test_set)},
        "settings": {"rules": rule_list, "methods": [j[0] for j in jobs], "prune_layers": list(layers),
                     "layer_controls": layer_controls, "step_size": step_size, "sae_rule": sae_rule,
                     "max_budget": max_budget, "patience": patience, "tol": DEFAULT_TOL},
        "methods": summaries,
        "results": results,
    }
    log_file = out_path / f"stop_seed{seed}.json"
    log_file.write_text(json.dumps(record, indent=2), encoding="utf-8")

    b = ctx.baseline
    typer.echo(f"Unedited: test acc={b['overall_acc']:.3f} wga={b['wga']:.3f}")
    typer.echo(f"{'method':<26}{'rule':<22}{'k':>4}{'acc':>8}{'wga':>8}  {'units per layer':<26}{'oracle k':>8}{'wga':>7}")
    oracle_by_method = {s["method"]: s for s in summaries}
    for r in results:
        o = oracle_by_method[r["method"]]
        mix = " ".join(f"{layer}:{n}" for layer, n in r["pruned_per_layer"].items())
        typer.echo(f"{r['method']:<26}{r['rule']:<22}{r['stopped_k']:>4}{r['overall_acc']:>8.3f}"
                   f"{r['wga']:>8.3f}  {mix:<26}{o['oracle_k']:>8}{o['oracle_wga']:>7.3f}")
    typer.echo(f"Saved {log_file}")


@app.command("track2")
def track2(
    seed: int = 0,
    rules: str = ",".join(RULES),
    methods: str = ",".join(TRACK2_ALL),
    max_rank: int = 8,
    center: bool = False,
    recalibrate: bool = False,
    patience: int = 2,
    epochs: int = 20,
    lr: float = 1e-3,
    sae_latent_dim: int = 512,
    sae_k: int = 16,
    sae_epochs: int = 30,
    sae_recipe: str = "topk_auxk",
    sae_examples: int = 0,
    sae_rule: str = "attribution",
    group_latents: int = 32,
    group_balance: str = "upsample",
    group_mad_k: float = 8.0,
    train_corr: float = 0.98,
    noise_std: float = 0.0,
    cal_size: int = 10_000,
    dataset: str = "colored_mnist",
    color_severity: int = 4,
    data_dir: str = "./data",
    out_dir: str = "./runs",
    device: str = "auto",
) -> None:
    """Track 2: erase directions from the hidden layer (folded into the classifier).

    Directions come from the score half of cal (SAE features, mistake-PCA,
    mistake mean-diff, or random); the rank is chosen by each stopping rule on
    the stop half. A test sweep over every rank is logged per method; its best
    rank ("oracle") uses test group labels and is a reference only.
    Baselines (sae_debias.baselines.track2; official procedures, see each module):
    "afr" (group labels for selection only), "afr_label_free" (our variant),
    "neurontune" (label-free), "dfr" (group-labeled reference row), and
    "leace_oracle" (color labels; oracle reference). All fit on the score half and
    select on the stop half only.
    Head-retraining methods (ours, label-free): "dfr_inferred" runs the DFR procedure on SAE-inferred
    aligned/conflicting pseudo-groups (within-class kNN outliers in SAE space, cutoff median +
    --group-mad-k MADs); "dfr_inferred_vote" is the earlier attribution-voting rule
    (--group-latents = how many harmful SAE features it considers);
    "dfr_inferred_errors" is the ablation that groups by ERM right/wrong instead, and
    "dfr_oracle_coarse" the reference on the TRUE aligned/conflicting split (group labels).
    --group-balance upsample (default) or subsample (official DFR; tiny with ~2% conflicting data).
    --center replaces removed components by their calibration mean instead of 0;
    --recalibrate refits the classifier bias after the edit (class labels only;
    applies to the Track 2 projections and the LEACE oracle).
    """
    rule_list = _parse_list(rules, RULES, "rules")
    method_list = _parse_list(methods, TRACK2_ALL, "methods")

    ctx = _setup(seed, epochs, lr, sae_latent_dim, sae_k, sae_epochs,
                 train_corr, noise_std, cal_size, data_dir, device,
                 sae_recipe=sae_recipe, sae_examples=sae_examples,
                 severity=color_severity, dataset=dataset)
    device = ctx.device
    score_loader, stop_loader = split_cal_dataset(ctx.cal_set, seed=seed)
    base_acc = ctx.baseline["overall_acc"]
    afr_cache = {}

    summaries, results = [], []
    for name in method_list:
        if name in TRACK2_HEAD_METHODS:
            scaler_loader = DataLoader(ctx.train_set, batch_size=512, shuffle=False, num_workers=0)
            res = run_dfr_inferred(_fresh_copy(ctx), score_loader, stop_loader, scaler_loader,
                                   n_classes=ctx.n_classes, source=TRACK2_HEAD_METHODS[name], sae=ctx.sae,
                                   max_latents=group_latents, balance=group_balance, mad_k=group_mad_k,
                                   true_conflict=true_conflict_from_groups(ctx.n_attr),
                                   seed=seed, method_name=name, device=device)
            metrics = evaluate_model(res["model"], ctx.test_loader, device=device, baseline_clean_acc=base_acc)
            extra = {k: v for k, v in res.get("extra", {}).items() if k != "configs"}
            family, supervision = (("track2_baseline", "group_labels_reference") if res["meta"]["uses_group_labels"]
                                   else ("track2_method", "label_free"))
            summaries.append({"method": name, "family": family, "supervision": supervision,
                              **extra, "configs": res.get("extra", {}).get("configs")})
            results.append({"method": name, "family": family, "supervision": supervision,
                            "rule": extra["selection"], "seed": seed, "rank": None, "rule_fired": None,
                            "meta": res["meta"], "trajectory": None,
                            "grouping_quality": extra.get("grouping_quality"), **metrics})
            continue
        if name in TRACK2_BASELINES:
            family = "track2_baseline"
            if name in ("afr", "afr_label_free"):
                if "sweep" not in afr_cache:   # one training sweep serves both selection rules
                    afr_cache["sweep"] = afr_sweep(_fresh_copy(ctx), score_loader, stop_loader, device=device)
                res = install_afr(_fresh_copy(ctx), afr_cache["sweep"],
                                  selection="val_wga" if name == "afr" else "label_free")
            elif name == "neurontune":
                res = run_neurontune(_fresh_copy(ctx), score_loader, stop_loader,
                                     n_classes=ctx.n_classes, seed=seed, device=device)
            elif name == "dfr":
                scaler_loader = DataLoader(ctx.train_set, batch_size=512, shuffle=False, num_workers=0)
                res = run_dfr(_fresh_copy(ctx), score_loader, stop_loader, scaler_loader,
                              n_classes=ctx.n_classes, seed=seed, device=device)
            else:  # leace_oracle
                n_attr = ctx.n_attr
                res = apply_leace(_fresh_copy(ctx), score_loader, lambda g: g % n_attr,   # attribute = group % n_attr
                                  recalibrate=recalibrate, seed=seed, device=device, concept_name="color")
            metrics = evaluate_model(res["model"], ctx.test_loader, device=device, baseline_clean_acc=base_acc)
            extra = {k: v for k, v in res.get("extra", {}).items() if k != "configs"}
            summaries.append({"method": name, "family": family, "supervision": TRACK2_BASELINES[name],
                              **extra, "configs": res.get("extra", {}).get("configs")})
            results.append({"method": name, "family": family, "supervision": TRACK2_BASELINES[name],
                            "rule": extra.get("selection", "oracle"), "seed": seed,
                            "rank": int(res["budget_used"]), "rule_fired": None, "meta": res["meta"],
                            "trajectory": None, **metrics})
            continue

        # 1. Directions from the score half (label-free).
        D = FINDERS[name](_fresh_copy(ctx), score_loader, device, sae=ctx.sae, max_rank=max_rank, seed=seed,
                          rule=sae_rule)

        # 2. Test sweep over every rank (reference only: uses test group labels).
        editor = RankEditor(_fresh_copy(ctx), D, score_loader, center=center,
                            recalibrate=recalibrate, device=device)
        sweep = []
        for r in range(min(max_rank, editor.max_rank) + 1):
            editor.set_rank(r)
            m = evaluate_model(editor.model, ctx.test_loader, device=device, baseline_clean_acc=base_acc)
            sweep.append({"rank": r, "overall_acc": m["overall_acc"], "wga": m["wga"],
                          "group_accs": m["group_accs"], "clean_acc_drop": m["clean_acc_drop"]})
        oracle = max(sweep, key=lambda r: r["wga"])
        family, supervision = "track2_method", ("control" if name == "random" else "label_free")
        summaries.append({
            "method": name,
            "family": family,
            "supervision": supervision,
            "n_directions": int(D.shape[0]),
            "directions": D.tolist(),
            "test_sweep": sweep,
            "oracle_rank": oracle["rank"],
            "oracle_wga": oracle["wga"],
            "oracle_note": "Best rank by TEST worst-group accuracy (uses group labels). Reference only.",
        })

        # 3. Each stopping rule picks the rank on the stop half only.
        for rule in rule_list:
            res = project_with_stopping(_fresh_copy(ctx), D, score_loader, stop_loader, rule,
                                        max_rank=max_rank, center=center, recalibrate=recalibrate,
                                        patience=patience, device=device, method_name=name)
            metrics = evaluate_model(res["model"], ctx.test_loader, device=device, baseline_clean_acc=base_acc)
            results.append({
                "method": name,
                "family": family,
                "supervision": supervision,
                "rule": rule,
                "seed": seed,
                "rank": res["budget_used"],
                "rule_fired": res["extra"]["rule_fired"],
                "meta": res["meta"],
                "trajectory": res["extra"]["trajectory"],
                **metrics,
            })

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    suffix = ("_center" if center else "") + ("_recal" if recalibrate else "")
    record = {
        "seed": seed,
        "device": device,
        "env": ctx.env,
        "baseline": ctx.baseline,
        "train_info": ctx.train_info,
        "sae_info": ctx.sae_info,
        "data": ctx.data_info,
        "split_sizes": {"train": len(ctx.train_set), "cal": len(ctx.cal_set),
                        "score": len(score_loader.dataset), "stop": len(stop_loader.dataset),
                        "test": len(ctx.test_set)},
        "settings": {"rules": rule_list, "methods": method_list, "max_rank": max_rank, "sae_rule": sae_rule,
                     "group_latents": group_latents, "group_balance": group_balance, "group_mad_k": group_mad_k,
                     "center": center, "recalibrate": recalibrate, "patience": patience,
                     "tol": DEFAULT_TOL},
        "methods": summaries,
        "results": results,
    }
    log_file = out_path / f"track2_seed{seed}{suffix}.json"
    log_file.write_text(json.dumps(record, indent=2), encoding="utf-8")

    b = ctx.baseline
    typer.echo(f"Unedited: test acc={b['overall_acc']:.3f} wga={b['wga']:.3f}  "
               f"(center={center}, recalibrate={recalibrate})")
    typer.echo(f"{'method':<20}{'rule':<22}{'rank':>5}{'acc':>8}{'wga':>8}   {'oracle rank':>11}{'wga':>7}")
    oracle_by_method = {s["method"]: s for s in summaries}
    for r in results:
        o = oracle_by_method[r["method"]]
        orank = f"{o['oracle_rank']:>11}{o['oracle_wga']:>7.3f}" if "oracle_rank" in o else f"{'-':>11}{'-':>7}"
        rank = "-" if r["rank"] is None else r["rank"]
        typer.echo(f"{r['method']:<20}{r['rule']:<22}{rank:>5}{r['overall_acc']:>8.3f}"
                   f"{r['wga']:>8.3f}   {orank}")
    typer.echo(f"Saved {log_file}")


@app.command("jtt")
def jtt_cmd(
    seed: int = 0,
    t_grid: str = "1,2",
    up_weights: str = "20,50,100",
    epochs: int = 20,
    lr: float = 1e-3,
    train_corr: float = 0.98,
    noise_std: float = 0.0,
    cal_size: int = 10_000,
    dataset: str = "colored_mnist",
    color_severity: int = 4,
    data_dir: str = "./data",
    out_dir: str = "./runs",
    device: str = "auto",
) -> None:
    """Reference baseline for ALL tracks: JTT (Liu et al., 2021), full two-stage retraining.

    Official procedure (sae_debias.baselines.all_tracks.jtt): error set from an ERM
    checkpoint at epoch T, retrain from scratch with errors upsampled; early stopping and
    (T, up_weight) chosen by stop-half worst-group accuracy (group labels). Uses the same
    data, cal split and test set as `stop` / `track2` for this seed. Slow: one stage-2
    training run per (T, up_weight).
    """
    set_seed(seed)
    device = pick_device(device)
    train_set, cal_set, test_set, data_info = _load_data(
        dataset, seed, data_dir, train_corr, noise_std, cal_size, color_severity)
    _, stop_loader = split_cal_dataset(cal_set, seed=seed)
    test_loader = DataLoader(test_set, batch_size=256, shuffle=False, num_workers=0)
    ts = [int(v) for v in t_grid.split(",") if v.strip()]
    ups = [int(v) for v in up_weights.split(",") if v.strip()]

    n_classes = data_info["n_classes"]
    res = run_jtt(lambda: ShortcutCNN(num_classes=n_classes), train_set, stop_loader,
                  t_grid=ts, up_weights=ups, epochs=epochs, lr=lr, seed=seed, device=device)
    metrics = evaluate_model(res["model"], test_loader, device=device)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    record = {
        "seed": seed,
        "device": device,
        "env": environment_info(device),
        "data": data_info,
        "settings": {"t_grid": ts, "up_weights": ups, "epochs": epochs, "lr": lr},
        "results": [{"method": "jtt", "family": "all_tracks_reference",
                     "supervision": "group_labels_reference", "rule": "group_labeled_wga",
                     "seed": seed, "meta": res["meta"], **res["extra"], **metrics}],
    }
    log_file = out_path / f"jtt_seed{seed}.json"
    log_file.write_text(json.dumps(record, indent=2), encoding="utf-8")
    sel = res["extra"]["selected"]
    typer.echo(f"JTT seed {seed}: T={sel['T']} up_weight={sel['up_weight']} epoch={sel['epoch']} | "
               f"test acc={metrics['overall_acc']:.3f} wga={metrics['wga']:.3f}")
    typer.echo(f"Saved {log_file}")


def _parse_seeds(spec: str) -> list[int]:
    """'0-7' -> [0..7]; '0,2,5' -> [0, 2, 5]; '3' -> [3]."""
    seeds: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            lo, hi = part.split("-")
            seeds += list(range(int(lo), int(hi) + 1))
        elif part:
            seeds.append(int(part))
    return seeds


@app.command("sweep")
def sweep(
    seeds: str = "0-7",
    commands: str = "stop,track2,jtt",
    out_dir: str = "./runs",
    device: str = "auto",
    recalibrate: bool = True,
    skip_existing: bool = True,
    data_dir: str = "./data",
    sae_recipe: str = "topk_auxk",
    sae_rule: str = "attribution",
    dataset: str = "colored_mnist",
    color_severity: int = 4,
) -> None:
    """Run several commands over several seeds in one process (any OS; no shell loop needed).

    Writes Track 1 to OUT_DIR/track1, Track 2 to OUT_DIR/track2 and JTT to OUT_DIR/baselines.
    With --skip-existing (default) a seed whose output file already exists is skipped, so an
    interrupted sweep can simply be restarted. Afterwards run `summarize --runs-dir OUT_DIR`.
    """
    seed_list = _parse_seeds(seeds)
    cmds = _parse_list(commands, ("stop", "track2", "jtt"), "commands")
    root = Path(out_dir)
    suffix = "_recal" if recalibrate else ""
    targets = {"stop": (root / "track1", "stop_seed{}.json"),
               "track2": (root / "track2", "track2_seed{}" + suffix + ".json"),
               "jtt": (root / "baselines", "jtt_seed{}.json")}
    for cmd in cmds:
        folder, pattern = targets[cmd]
        for seed in seed_list:
            if skip_existing and (folder / pattern.format(seed)).exists():
                typer.echo(f"[sweep] {cmd} seed {seed}: exists, skipping")
                continue
            typer.echo(f"[sweep] {cmd} seed {seed} -> {folder}")
            if cmd == "stop":
                stop(seed=seed, out_dir=str(folder), device=device, data_dir=data_dir, sae_recipe=sae_recipe,
                     sae_rule=sae_rule, dataset=dataset, color_severity=color_severity)
            elif cmd == "track2":
                track2(seed=seed, recalibrate=recalibrate, out_dir=str(folder), device=device, data_dir=data_dir,
                       sae_recipe=sae_recipe, sae_rule=sae_rule, dataset=dataset, color_severity=color_severity)
            else:
                jtt_cmd(seed=seed, out_dir=str(folder), device=device, data_dir=data_dir, dataset=dataset,
                        color_severity=color_severity)
    typer.echo(f"[sweep] done. Summarize with: python -m sae_debias.phase1.cli summarize --runs-dir {out_dir}")


@app.command("summarize")
def summarize_cmd(
    runs_dir: str = "./runs",
    out: str = "",
    csv_out: str = "",
    quiet: bool = False,
) -> None:
    """Summarize all runs under RUNS_DIR into a Markdown report (+ CSV of every row).

    Default outputs: RUNS_DIR/summary.md and RUNS_DIR/summary_rows.csv. See the
    "How to read" block at the top of the report, and sae_debias/phase1/summarize.py.
    """
    from sae_debias.phase1.summarize import summarize as build_summary

    report = build_summary(runs_dir, out or None, csv_out or None)
    if not quiet:
        typer.echo(report)
    out_path = Path(out) if out else Path(runs_dir) / "summary.md"
    typer.echo(f"Saved {out_path} and {out_path.with_name(out_path.stem + '_rows.csv')}")


if __name__ == "__main__":
    app()
