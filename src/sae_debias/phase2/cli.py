"""Phase 2 CLI: Multi-Shortcut MNIST (LfF setup, 5 disjoint cue types).

Examples (run from the repo root):
  python -m sae_debias.phase2.cli train-erm --seed 0      # train + cache ERM, print per-cue table
  python -m sae_debias.phase2.cli stop --seeds 0          # Track 1: pruning + stopping rules
  python -m sae_debias.phase2.cli stop --seeds 0-7        # all seeds
  python -m sae_debias.phase2.cli track2 --seeds 0        # Track 2: direction projection + baselines
  python -m sae_debias.phase2.cli jtt --seeds 0           # JTT reference (full retraining, slow)

`stop` runs the SAME Track 1 code as `phase1.cli stop` (same methods, rules, cross-layer
unit ranking over conv1/conv2/hidden, per-layer controls, score/stop halves of cal, SAE
attribution rule, test sweep over every k). Two things are Phase 2 specific:

1. Per-cue readout at every k (analysis only, uses test cue labels):
     cue gap    = test acc on cue-aligned minus cue-conflicting images of that cue type
                  (how much the model still relies on it; 0 = ignored)
     clean acc  = test acc on images with no cue (damage to real digit reading)
   This answers the Phase 2 question: does a method fix only the dominant cue, or all of them?
2. ERM is trained once per seed and cached, so every method/rule/budget prunes the same model.

You can also run the shared Phase 1 CLI on this dataset (`phase1.cli stop --dataset
multicue_mnist`); you get the same pruning but without the per-cue readout.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch
import typer
from torch.utils.data import DataLoader

from sae_debias.baselines.all_tracks.jtt import jtt as run_jtt
from sae_debias.baselines.track2.afr import afr_sweep, install_afr
from sae_debias.baselines.track2.dfr import dfr as run_dfr
from sae_debias.baselines.track2.leace import apply_leace
from sae_debias.baselines.track2.neurontune import neurontune as run_neurontune
from sae_debias.core.device import environment_info, pick_device
from sae_debias.core.eval import evaluate_model
from sae_debias.core.protocol import set_seed
from sae_debias.core.stopping import DEFAULT_TOL, RULES, budget_steps, split_cal_dataset
from sae_debias.datasets import multicue_mnist as mc
from sae_debias.models.cnn import ShortcutCNN, hidden_activations
from sae_debias.models.sae import train_topk_sae
from sae_debias.models.train import train_erm
from sae_debias.track1.pruning import SCORERS
from sae_debias.track1.stopping import iterative_prune_with_stopping, prune_along_ranking, ranking_from_scores
from sae_debias.track1.units import apply_pruned, describe, parse_layers, total_units
from sae_debias.track2.directions import FINDERS
from sae_debias.track2.projection import RankEditor, project_with_stopping

app = typer.Typer(help="Multi-Shortcut MNIST (Phase 2) experiments")

# Same as phase1.cli (DCWP is disabled there too; "random" is the control).
STOP_METHODS = ("sae_guided", "oneshot_gradient", "iterative_gradient", "magnitude", "random")
_RANDOM_SEED_OFFSET = 4000   # same as phase1.cli

# Track 2: same methods and baselines as phase1.cli (see its TRACK2_* comments). Phase 2 changes
# only the LEACE oracle: it erases ALL cue types jointly (one one-hot block per cue type), and
# `leace@<cue>` rows (--leace-per-cue) erase one cue type at a time to show interference.
TRACK2_METHODS = ("sae", "mistake_pca", "mean_diff", "random")
TRACK2_BASELINES = {
    "afr": "group_labels_for_selection",
    "afr_label_free": "label_free",
    "neurontune": "label_free",
    "dfr": "group_labels_reference",
    "leace_oracle": "concept_labels_oracle",
}
TRACK2_ALL = TRACK2_METHODS + tuple(TRACK2_BASELINES)


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------

def _parse_list(value: str, allowed, what: str) -> list[str]:
    items = [v.strip() for v in value.split(",") if v.strip()]
    bad = [v for v in items if v not in allowed]
    if bad or not items:
        raise typer.BadParameter(f"unknown {what} {bad}; choose from {list(allowed)}")
    return items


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


def cue_readout(info: dict, per_example_correct) -> dict:
    """Per-cue view of one evaluation (analysis only). `info` = mc.cue_info(test_set)."""
    correct = torch.as_tensor(per_example_correct, dtype=torch.float)
    slices, aligned = info["slices"], info["aligned"]

    def acc(mask):
        return round(float(correct[mask].mean()), 4) if mask.any() else None

    out = {"clean_acc": acc(slices == 0), "cue_aligned_acc": {}, "cue_conflict_acc": {}, "cue_gaps": {}}
    for s, name in enumerate(info["cue_names"], start=1):
        a, c = acc((slices == s) & aligned), acc((slices == s) & ~aligned)
        out["cue_aligned_acc"][name], out["cue_conflict_acc"][name] = a, c
        out["cue_gaps"][name] = round(a - c, 4) if a is not None and c is not None else None
    return out


def mistake_mix(model, loader, info: dict, device) -> dict:
    """How many mistakes in `loader` come from each slice (logged for analysis only, never given
    to a method). Shows which cue the mistake-driven methods will mostly be pushed toward."""
    _, mistakes, _ = hidden_activations(model, loader, device=device)
    names = ["clean"] + list(info["cue_names"])
    return {names[s]: int(((info["slices"] == s) & mistakes).sum()) for s in range(len(names))}


def _gaps_str(gaps: dict) -> str:
    return " ".join(f"{c[:4]}{100 * g:+6.1f}" for c, g in gaps.items())


def run_dir(out_dir: str, num_cues: int, train_corr: float, severity: int, noise_std: float) -> Path:
    path = Path(out_dir) / f"phase2_k{num_cues}_corr{train_corr}_sev{severity}_noise{noise_std}"
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_or_train_erm(*, seed, num_cues, train_corr, severity, noise_std, epochs, lr, data_dir, out_dir,
                      device, force=False):
    """Return (model, report, (train, cal, test)). Trains only if no cached checkpoint exists."""
    set_seed(seed)
    train_set, cal_set, test_set = mc.load(data_dir, seed, train_corr=train_corr, severity=severity,
                                           noise_std=noise_std, num_cues=num_cues)
    folder = run_dir(out_dir, num_cues, train_corr, severity, noise_std)
    ckpt, report_path = folder / f"erm_seed{seed}.pt", folder / f"erm_seed{seed}.json"

    model = ShortcutCNN(num_classes=mc.NUM_CLASSES)
    if ckpt.exists() and report_path.exists() and not force:
        model.load_state_dict(torch.load(ckpt, map_location="cpu"))
        return model.to(device), json.loads(report_path.read_text()), (train_set, cal_set, test_set)

    typer.echo(f"[erm] seed {seed}: training {epochs} epochs on {device} ...")
    start = time.perf_counter()
    model, train_info = train_erm(model, DataLoader(train_set, batch_size=128, shuffle=True),
                                  epochs=epochs, lr=lr, device=device)
    train_sec = time.perf_counter() - start

    test = evaluate_model(model, DataLoader(test_set, batch_size=256), device=device)
    cal = evaluate_model(model, DataLoader(cal_set, batch_size=256), device=device)
    report = {
        "seed": seed, "dataset": "multicue_mnist", "num_cues": num_cues, "train_corr": train_corr,
        "severity": severity, "noise_std": noise_std,
        "data_fingerprint": mc.data_fingerprint(train_set, cal_set, test_set),
        "epochs": epochs, "lr": lr, "device": device, "train_sec": round(train_sec, 1),
        "test_overall_acc": test["overall_acc"], "test_wga": test["wga"],
        **cue_readout(mc.cue_info(test_set), test["per_example_correct"]),
        "cal_acc": cal["overall_acc"],
        "cal_num_mistakes": int(round((1 - cal["overall_acc"]) * cal["num_examples"])),
        "history": train_info["history"],
    }
    torch.save(model.state_dict(), ckpt)
    report_path.write_text(json.dumps(report, indent=2))
    return model, report, (train_set, cal_set, test_set)


def _fresh_copy(model: ShortcutCNN, device: str) -> ShortcutCNN:
    candidate = ShortcutCNN(num_classes=mc.NUM_CLASSES)
    candidate.load_state_dict(model.state_dict())
    return candidate.to(device)


@app.callback()
def main() -> None:
    """Multi-Shortcut MNIST experiment commands."""


# ----------------------------------------------------------------------------
# ERM
# ----------------------------------------------------------------------------

@app.command("train-erm")
def train_erm_cmd(
    seed: int = 0,
    num_cues: int = 5,
    train_corr: float = 0.98,
    color_severity: int = 4,
    noise_std: float = 0.0,
    epochs: int = 20,
    lr: float = 1e-3,
    data_dir: str = "./data",
    out_dir: str = "./runs",
    device: str = "auto",
    force: bool = False,
) -> None:
    """Train (or load cached) ERM for one seed and print per-cue shortcut strength."""
    device = pick_device(device)
    _, r, _ = load_or_train_erm(seed=seed, num_cues=num_cues, train_corr=train_corr, severity=color_severity,
                                noise_std=noise_std, epochs=epochs, lr=lr, data_dir=data_dir,
                                out_dir=out_dir, device=device, force=force)
    typer.echo(f"\nERM seed={seed}  device={r['device']}  train time={r['train_sec']}s")
    typer.echo(f"  overall acc  {r['test_overall_acc']:.3f}")
    typer.echo(f"  clean acc    {r['clean_acc']:.3f}   (no-cue images: real digit skill)")
    typer.echo(f"  WGA          {r['test_wga']:.3f}   (worst of the 100 (digit, cue value) cells)")
    typer.echo(f"  cal mistakes {r['cal_num_mistakes']}   (signal available to mistake-driven methods)")
    typer.echo("\n  cue        aligned  conflict   gap  (gap = how much the model relies on the cue)")
    for cue, gap in r["cue_gaps"].items():
        typer.echo(f"  {cue:<9}  {r['cue_aligned_acc'][cue]:.3f}    {r['cue_conflict_acc'][cue]:.3f}    {gap:+.3f}")


# ----------------------------------------------------------------------------
# Track 1: pruning + stopping rules (mirrors phase1.cli stop)
# ----------------------------------------------------------------------------

def _stop_one_seed(*, seed, rule_list, method_list, layers, layer_controls, step_size, max_budget, patience,
                   num_cues, train_corr, severity, noise_std, epochs, lr, sae_latent_dim, sae_k, sae_epochs,
                   sae_recipe, sae_rule, data_dir, out_dir, device) -> Path:
    model, erm_report, (train_set, cal_set, test_set) = load_or_train_erm(
        seed=seed, num_cues=num_cues, train_corr=train_corr, severity=severity, noise_std=noise_std,
        epochs=epochs, lr=lr, data_dir=data_dir, out_dir=out_dir, device=device)
    set_seed(seed)
    test_loader = DataLoader(test_set, batch_size=256, shuffle=False)
    test_info = mc.cue_info(test_set)
    baseline = evaluate_model(model, test_loader, device=device)
    base_acc = baseline["overall_acc"]

    typer.echo(f"[stop] seed {seed}: training SAE ...")
    acts, _, _ = hidden_activations(model, DataLoader(train_set, batch_size=256, shuffle=False), device=device)
    sae, sae_info = train_topk_sae(acts, latent_dim=sae_latent_dim, k=sae_k, epochs=sae_epochs, lr=1e-3,
                                   seed=seed, device=device, recipe=sae_recipe)

    score_loader, stop_loader = split_cal_dataset(cal_set, seed=seed)
    jobs = [(name, name, layers) for name in method_list]
    if layer_controls and len(layers) > 1:           # same per-layer control rows as phase1.cli
        for base in ("oneshot_gradient", "random"):
            if base in method_list:
                jobs += [(f"{base}@{layer}", base, (layer,)) for layer in layers]
    fresh = lambda: _fresh_copy(model, device)  # noqa: E731

    summaries, results = [], []
    for name, base_name, lys in jobs:
        typer.echo(f"[stop] seed {seed}: {name}")
        settings = dict(step_size=step_size, max_budget=max_budget, patience=patience, device=device, layers=lys)
        n_units = total_units(model, lys)
        # 1. Fixed pruning order (best first), scored on the score half only.
        iterative_fixed, scores = None, None
        if base_name == "iterative_gradient":
            iterative_fixed = iterative_prune_with_stopping(fresh(), score_loader, stop_loader, "fixed", **settings)
            order, n_eligible = iterative_fixed["extra"]["pruned_indices"], n_units
        else:
            if base_name == "random":
                gen = torch.Generator().manual_seed(seed + _RANDOM_SEED_OFFSET)
                scores = torch.rand(n_units, generator=gen)
            else:
                scores = SCORERS[base_name](fresh(), score_loader, device, sae=sae, rule=sae_rule, layers=lys)
            order = ranking_from_scores(scores)
            n_eligible = int(torch.isfinite(scores).sum())    # SAE guidance never picks conv units
        ks = [0] + budget_steps(step_size, max_budget, n_eligible)

        # 2. Test sweep over every k with the per-cue readout (reference only: test labels).
        sweep_model, sweep = fresh(), []
        for k in ks:
            apply_pruned(sweep_model, order[:k], lys)
            m = evaluate_model(sweep_model, test_loader, device=device, baseline_clean_acc=base_acc)
            sweep.append({"k": k, "overall_acc": m["overall_acc"], "wga": m["wga"],
                          "group_accs": m["group_accs"], "clean_acc_drop": m["clean_acc_drop"],
                          "pruned_per_layer": describe(sweep_model, order[:k], lys)["pruned_per_layer"],
                          **cue_readout(test_info, m["per_example_correct"])})
        oracle = max(sweep, key=lambda r: r["wga"])
        summaries.append({"method": name, "layers": list(lys), "order": list(order), "test_sweep": sweep,
                          "oracle_k": oracle["k"], "oracle_wga": oracle["wga"],
                          "oracle_note": "Best k by TEST worst-group accuracy (uses group labels). Reference only."})

        # 3. Each stopping rule, judged on the stop half only.
        for rule in rule_list:
            if base_name == "iterative_gradient":
                res = iterative_fixed if rule == "fixed" else iterative_prune_with_stopping(
                    fresh(), score_loader, stop_loader, rule, **settings)
            else:
                res = prune_along_ranking(fresh(), scores, stop_loader, rule, method_name=name, **settings)
            m = evaluate_model(res["model"], test_loader, device=device, baseline_clean_acc=base_acc)
            results.append({
                "method": name, "rule": rule, "seed": seed, "stopped_k": res["budget_used"],
                "rule_fired": res["extra"]["rule_fired"], "meta": res["meta"],
                "trajectory": res["extra"]["trajectory"], "pruned_indices": res["extra"]["pruned_indices"],
                "layers": list(lys), "pruned_per_layer": res["extra"]["pruned_per_layer"],
                "pruned_units": res["extra"]["pruned_units"],
                **cue_readout(test_info, m["per_example_correct"]), **m,
            })

    folder = run_dir(out_dir, num_cues, train_corr, severity, noise_std) / "track1"
    folder.mkdir(parents=True, exist_ok=True)
    record = {
        "phase": 2, "seed": seed, "device": device, "env": environment_info(device),
        "baseline": baseline, "baseline_cues": cue_readout(test_info, baseline["per_example_correct"]),
        "erm": erm_report,
        "sae_info": {"latent_dim": sae_latent_dim, "k": sae_k, "epochs": sae_epochs, "lr": 1e-3,
                     "recipe": sae_info["recipe"], "n_train_activations": sae_info["n_train_activations"],
                     "health": sae_info["health"], "history": sae_info["history"]},
        "data": {"dataset": "multicue_mnist", "name": mc.NAME, "n_classes": mc.NUM_CLASSES, "n_attr": mc.N_ATTR,
                 "cues": list(test_info["cue_names"]), "train_corr": train_corr, "test_corr": 0.10,
                 "severity": severity, "noise_std": noise_std, "cal_size": len(cal_set),
                 "fingerprint": mc.data_fingerprint(train_set, cal_set, test_set)},
        "split_sizes": {"train": len(train_set), "cal": len(cal_set), "score": len(score_loader.dataset),
                        "stop": len(stop_loader.dataset), "test": len(test_set)},
        "score_half_mistake_mix": mistake_mix(model, score_loader, mc.cue_info(score_loader.dataset), device),
        "settings": {"rules": rule_list, "methods": [j[0] for j in jobs], "prune_layers": list(layers),
                     "layer_controls": layer_controls, "step_size": step_size, "sae_rule": sae_rule,
                     "max_budget": max_budget, "patience": patience, "tol": DEFAULT_TOL},
        "methods": summaries,
        "results": results,
    }
    log_file = folder / f"stop_seed{seed}.json"
    log_file.write_text(json.dumps(record, indent=2), encoding="utf-8")

    # Console summary.
    b = record["baseline_cues"]
    typer.echo(f"\nSeed {seed} unedited: acc={baseline['overall_acc']:.3f} wga={baseline['wga']:.3f} "
               f"clean={b['clean_acc']:.3f} | cue gaps (pts): {_gaps_str(b['cue_gaps'])}")
    typer.echo(f"Score-half mistakes by slice (analysis only): {record['score_half_mistake_mix']}")
    typer.echo(f"\nTest sweep (reference) at fixed k:\n{'method':<26}{'k':>4}{'wga':>7}{'clean':>7}   cue gaps (pts)")
    for s in summaries:
        for row in s["test_sweep"]:
            if row["k"] in (8, 16, 32, 64):
                typer.echo(f"{s['method']:<26}{row['k']:>4}{row['wga']:>7.3f}{row['clean_acc']:>7.3f}   "
                           f"{_gaps_str(row['cue_gaps'])}")
    typer.echo(f"\nStopping rules:\n{'method':<26}{'rule':<22}{'k':>4}{'wga':>7}{'clean':>7}  units per layer")
    for r in results:
        mix = " ".join(f"{layer}:{n}" for layer, n in r["pruned_per_layer"].items())
        typer.echo(f"{r['method']:<26}{r['rule']:<22}{r['stopped_k']:>4}{r['wga']:>7.3f}{r['clean_acc']:>7.3f}  {mix}")
    typer.echo(f"Saved {log_file}")
    return log_file


@app.command("stop")
def stop(
    seeds: str = typer.Option("0", help="'0', '0,2' or '0-7'"),
    rules: str = ",".join(RULES),
    methods: str = ",".join(STOP_METHODS),
    prune_layers: str = "conv1,conv2,hidden",
    layer_controls: bool = True,
    step_size: int = 4,
    max_budget: int = 64,
    patience: int = 2,
    num_cues: int = 5,
    train_corr: float = 0.98,
    color_severity: int = 4,
    noise_std: float = 0.0,
    epochs: int = 20,
    lr: float = 1e-3,
    sae_latent_dim: int = 512,
    sae_k: int = 16,
    sae_epochs: int = 30,
    sae_recipe: str = "topk_auxk",
    sae_rule: str = "attribution",
    data_dir: str = "./data",
    out_dir: str = "./runs",
    device: str = "auto",
    skip_existing: bool = True,
) -> None:
    """Track 1 on Multi-Shortcut MNIST: every method x every stopping rule, cross-layer units,
    plus a per-cue test sweep. Same defaults and procedure as phase1.cli stop."""
    rule_list = _parse_list(rules, RULES, "rules")
    method_list = _parse_list(methods, STOP_METHODS, "methods")
    try:
        layers = parse_layers(prune_layers)
    except ValueError as e:
        raise typer.BadParameter(str(e))
    device = pick_device(device)
    for seed in _parse_seeds(seeds):
        target = run_dir(out_dir, num_cues, train_corr, color_severity, noise_std) / "track1" / f"stop_seed{seed}.json"
        if skip_existing and target.exists():
            typer.echo(f"[stop] seed {seed}: {target} exists, skipping (--no-skip-existing to rerun)")
            continue
        _stop_one_seed(seed=seed, rule_list=rule_list, method_list=method_list, layers=layers,
                       layer_controls=layer_controls, step_size=step_size, max_budget=max_budget,
                       patience=patience, num_cues=num_cues, train_corr=train_corr, severity=color_severity,
                       noise_std=noise_std, epochs=epochs, lr=lr, sae_latent_dim=sae_latent_dim, sae_k=sae_k,
                       sae_epochs=sae_epochs, sae_recipe=sae_recipe, sae_rule=sae_rule, data_dir=data_dir,
                       out_dir=out_dir, device=device)


# ----------------------------------------------------------------------------
# Track 2: direction projection + baselines (mirrors phase1.cli track2)
# ----------------------------------------------------------------------------

def cue_concept_matrix(info: dict, cues=None) -> torch.Tensor:
    """Concept labels for the LEACE oracle: one one-hot block of N_ATTR columns per cue type.
    Row i has a 1 in block s at column cue_value when image i carries cue type s; clean images
    (and images of cue types not in `cues`) are all-zero. Order = dataset item order."""
    names = list(info["cue_names"])
    keep = names if cues is None else list(cues)
    Z = torch.zeros(len(info["slices"]), len(keep) * mc.N_ATTR)
    for b, name in enumerate(keep):
        s = names.index(name) + 1
        rows = torch.nonzero(info["slices"] == s).flatten()
        Z[rows, b * mc.N_ATTR + info["cue_values"][rows]] = 1.0
    return Z


def _track2_one_seed(*, seed, rule_list, method_list, max_rank, center, recalibrate, patience, leace_per_cue, tag,
                     num_cues, train_corr, severity, noise_std, epochs, lr, sae_latent_dim, sae_k, sae_epochs,
                     sae_recipe, sae_rule, data_dir, out_dir, device) -> Path:
    model, erm_report, (train_set, cal_set, test_set) = load_or_train_erm(
        seed=seed, num_cues=num_cues, train_corr=train_corr, severity=severity, noise_std=noise_std,
        epochs=epochs, lr=lr, data_dir=data_dir, out_dir=out_dir, device=device)
    set_seed(seed)
    test_loader = DataLoader(test_set, batch_size=256, shuffle=False)
    test_info = mc.cue_info(test_set)
    baseline = evaluate_model(model, test_loader, device=device)
    base_acc = baseline["overall_acc"]

    typer.echo(f"[track2] seed {seed}: training SAE ...")
    acts, _, _ = hidden_activations(model, DataLoader(train_set, batch_size=256, shuffle=False), device=device)
    sae, sae_info = train_topk_sae(acts, latent_dim=sae_latent_dim, k=sae_k, epochs=sae_epochs, lr=1e-3,
                                   seed=seed, device=device, recipe=sae_recipe)

    score_loader, stop_loader = split_cal_dataset(cal_set, seed=seed)
    score_info = mc.cue_info(score_loader.dataset)
    fresh = lambda: _fresh_copy(model, device)  # noqa: E731

    def evaluate(m):
        metrics = evaluate_model(m, test_loader, device=device, baseline_clean_acc=base_acc)
        return {**cue_readout(test_info, metrics["per_example_correct"]), **metrics}

    jobs = list(method_list)
    if leace_per_cue and "leace_oracle" in method_list:
        jobs += [f"leace@{cue}" for cue in test_info["cue_names"]]

    summaries, results, afr_cache = [], [], {}
    for name in jobs:
        typer.echo(f"[track2] seed {seed}: {name}")
        if name in TRACK2_BASELINES or name.startswith("leace@"):
            supervision = TRACK2_BASELINES.get(name, "concept_labels_oracle")
            if name in ("afr", "afr_label_free"):
                if "sweep" not in afr_cache:   # one training sweep serves both selection rules
                    afr_cache["sweep"] = afr_sweep(fresh(), score_loader, stop_loader, device=device)
                res = install_afr(fresh(), afr_cache["sweep"],
                                  selection="val_wga" if name == "afr" else "label_free")
            elif name == "neurontune":
                res = run_neurontune(fresh(), score_loader, stop_loader, n_classes=mc.NUM_CLASSES,
                                     seed=seed, device=device)
            elif name == "dfr":
                scaler_loader = DataLoader(train_set, batch_size=512, shuffle=False)
                res = run_dfr(fresh(), score_loader, stop_loader, scaler_loader, n_classes=mc.NUM_CLASSES,
                              seed=seed, device=device)
            else:  # leace_oracle (all cue types jointly) or leace@<cue> (one cue type)
                cues = None if name == "leace_oracle" else [name.split("@", 1)[1]]
                # Whole score half, cue labels residualized on the digit (class-conditional erasure).
                # Group balancing (Phase 1's recipe) keeps only ~60 images here: the rarest
                # (digit, cue value) cells hold ~1 image, too few to fit a 50-column eraser.
                res = apply_leace(fresh(), score_loader, concept_matrix=cue_concept_matrix(score_info, cues),
                                  residualize_on_labels=True, balance_groups=False,
                                  recalibrate=recalibrate, seed=seed, device=device,
                                  concept_name="all_cues" if cues is None else cues[0])
            extra = {k: v for k, v in res.get("extra", {}).items() if k != "configs"}
            summaries.append({"method": name, "family": "track2_baseline", "supervision": supervision,
                              **extra, "configs": res.get("extra", {}).get("configs")})
            results.append({"method": name, "family": "track2_baseline", "supervision": supervision,
                            "rule": extra.get("selection", "oracle"), "seed": seed,
                            "rank": int(res["budget_used"]), "rule_fired": None, "meta": res["meta"],
                            "trajectory": None, **evaluate(res["model"])})
            continue

        # 1. Directions from the score half (label-free).
        D = FINDERS[name](fresh(), score_loader, device, sae=sae, max_rank=max_rank, seed=seed, rule=sae_rule)

        # 2. Test sweep over every rank with the per-cue readout (reference only: test labels).
        editor = RankEditor(fresh(), D, score_loader, center=center, recalibrate=recalibrate, device=device)
        sweep = []
        for r in range(min(max_rank, editor.max_rank) + 1):
            editor.set_rank(r)
            m = evaluate(editor.model)
            sweep.append({"rank": r, **{k: m[k] for k in ("overall_acc", "wga", "group_accs", "clean_acc_drop",
                                                          "clean_acc", "cue_aligned_acc", "cue_conflict_acc",
                                                          "cue_gaps")}})
        oracle = max(sweep, key=lambda row: row["wga"])
        family, supervision = "track2_method", ("control" if name == "random" else "label_free")
        summaries.append({"method": name, "family": family, "supervision": supervision,
                          "n_directions": int(D.shape[0]), "directions": D.tolist(), "test_sweep": sweep,
                          "oracle_rank": oracle["rank"], "oracle_wga": oracle["wga"],
                          "oracle_note": "Best rank by TEST worst-group accuracy (uses group labels). Reference only."})

        # 3. Each stopping rule picks the rank on the stop half only.
        for rule in rule_list:
            res = project_with_stopping(fresh(), D, score_loader, stop_loader, rule, max_rank=max_rank,
                                        center=center, recalibrate=recalibrate, patience=patience,
                                        device=device, method_name=name)
            results.append({"method": name, "family": family, "supervision": supervision, "rule": rule,
                            "seed": seed, "rank": res["budget_used"], "rule_fired": res["extra"]["rule_fired"],
                            "meta": res["meta"], "trajectory": res["extra"]["trajectory"],
                            **evaluate(res["model"])})

    folder = run_dir(out_dir, num_cues, train_corr, severity, noise_std) / "track2"
    folder.mkdir(parents=True, exist_ok=True)
    suffix = _track2_suffix(center, recalibrate, tag)
    record = {
        "phase": 2, "seed": seed, "tag": tag, "device": device, "env": environment_info(device),
        "baseline": baseline, "baseline_cues": cue_readout(test_info, baseline["per_example_correct"]),
        "erm": erm_report,
        "sae_info": {"latent_dim": sae_latent_dim, "k": sae_k, "epochs": sae_epochs, "lr": 1e-3,
                     "recipe": sae_info["recipe"], "n_train_activations": sae_info["n_train_activations"],
                     "health": sae_info["health"], "history": sae_info["history"]},
        "data": {"dataset": "multicue_mnist", "name": mc.NAME, "n_classes": mc.NUM_CLASSES, "n_attr": mc.N_ATTR,
                 "cues": list(test_info["cue_names"]), "train_corr": train_corr, "test_corr": 0.10,
                 "severity": severity, "noise_std": noise_std, "cal_size": len(cal_set),
                 "fingerprint": mc.data_fingerprint(train_set, cal_set, test_set)},
        "split_sizes": {"train": len(train_set), "cal": len(cal_set), "score": len(score_loader.dataset),
                        "stop": len(stop_loader.dataset), "test": len(test_set)},
        "score_half_mistake_mix": mistake_mix(model, score_loader, score_info, device),
        "settings": {"rules": rule_list, "methods": jobs, "max_rank": max_rank, "sae_rule": sae_rule,
                     "center": center, "recalibrate": recalibrate, "patience": patience, "tol": DEFAULT_TOL},
        "methods": summaries,
        "results": results,
    }
    log_file = folder / f"track2_seed{seed}{suffix}.json"
    log_file.write_text(json.dumps(record, indent=2), encoding="utf-8")

    # Console summary.
    b = record["baseline_cues"]
    typer.echo(f"\nSeed {seed} unedited: acc={baseline['overall_acc']:.3f} wga={baseline['wga']:.3f} "
               f"clean={b['clean_acc']:.3f} | cue gaps (pts): {_gaps_str(b['cue_gaps'])}")
    typer.echo(f"Score-half mistakes by slice (analysis only): {record['score_half_mistake_mix']}")
    typer.echo(f"\nTest sweep (reference) by rank:\n{'method':<14}{'rank':>5}{'wga':>7}{'clean':>7}   cue gaps (pts)")
    for s in summaries:
        for row in s.get("test_sweep", []):
            if row["rank"] in (0, 1, 2, 4, 8):
                typer.echo(f"{s['method']:<14}{row['rank']:>5}{row['wga']:>7.3f}{row['clean_acc']:>7.3f}   "
                           f"{_gaps_str(row['cue_gaps'])}")
    typer.echo(f"\nResults:\n{'method':<16}{'rule':<22}{'rank':>5}{'acc':>7}{'wga':>7}{'clean':>7}   cue gaps (pts)")
    for r in results:
        typer.echo(f"{r['method']:<16}{str(r['rule']):<22}{r['rank']:>5}{r['overall_acc']:>7.3f}{r['wga']:>7.3f}"
                   f"{r['clean_acc']:>7.3f}   {_gaps_str(r['cue_gaps'])}")
    typer.echo(f"Saved {log_file}")
    return log_file


def _track2_suffix(center: bool, recalibrate: bool, tag: str) -> str:
    return ("_center" if center else "") + ("_recal" if recalibrate else "") + (f"_{tag}" if tag else "")


@app.command("track2")
def track2(
    seeds: str = typer.Option("0", help="'0', '0,2' or '0-7'"),
    rules: str = ",".join(RULES),
    methods: str = ",".join(TRACK2_ALL),
    max_rank: int = 8,
    center: bool = False,
    recalibrate: bool = typer.Option(True, help="refit the classifier bias after each edit (class labels "
                                                "only); on by default, as in the Phase 1 sweep"),
    leace_per_cue: bool = typer.Option(True, help="also run leace@<cue>: erase one cue type at a time"),
    patience: int = 2,
    num_cues: int = 5,
    train_corr: float = 0.98,
    color_severity: int = 4,
    noise_std: float = 0.0,
    epochs: int = 20,
    lr: float = 1e-3,
    sae_latent_dim: int = 512,
    sae_k: int = 16,
    sae_epochs: int = 30,
    sae_recipe: str = "topk_auxk",
    sae_rule: str = "attribution",
    data_dir: str = "./data",
    out_dir: str = "./runs",
    device: str = "auto",
    skip_existing: bool = True,
    tag: str = typer.Option("", help="added to the log name (track2_seed0_recal_<tag>.json), e.g. to rerun "
                                     "a subset of --methods without overwriting the full run"),
) -> None:
    """Track 2 on Multi-Shortcut MNIST: direction projection (sae, mistake_pca, mean_diff, random) x
    every stopping rule, plus the Track 2 baselines, with the per-cue readout at every rank.
    Same procedure as phase1.cli track2; reuses the cached ERM model from `train-erm` / `stop`.
    The LEACE oracle erases all cue types jointly; leace@<cue> rows erase one cue type each."""
    rule_list = _parse_list(rules, RULES, "rules")
    method_list = _parse_list(methods, TRACK2_ALL, "methods")
    device = pick_device(device)
    suffix = _track2_suffix(center, recalibrate, tag)
    for seed in _parse_seeds(seeds):
        target = (run_dir(out_dir, num_cues, train_corr, color_severity, noise_std) / "track2"
                  / f"track2_seed{seed}{suffix}.json")
        if skip_existing and target.exists():
            typer.echo(f"[track2] seed {seed}: {target} exists, skipping (--no-skip-existing to rerun)")
            continue
        _track2_one_seed(seed=seed, rule_list=rule_list, method_list=method_list, max_rank=max_rank,
                         center=center, recalibrate=recalibrate, patience=patience, leace_per_cue=leace_per_cue,
                         tag=tag, num_cues=num_cues, train_corr=train_corr, severity=color_severity, noise_std=noise_std,
                         epochs=epochs, lr=lr, sae_latent_dim=sae_latent_dim, sae_k=sae_k, sae_epochs=sae_epochs,
                         sae_recipe=sae_recipe, sae_rule=sae_rule, data_dir=data_dir, out_dir=out_dir,
                         device=device)


# ----------------------------------------------------------------------------
# JTT reference (all tracks; full retraining, slow)
# ----------------------------------------------------------------------------

@app.command("jtt")
def jtt_cmd(
    seeds: str = typer.Option("0", help="'0', '0,2' or '0-7'"),
    t_grid: str = "1,2",
    up_weights: str = "20,50,100",
    num_cues: int = 5,
    train_corr: float = 0.98,
    color_severity: int = 4,
    noise_std: float = 0.0,
    epochs: int = 20,
    lr: float = 1e-3,
    data_dir: str = "./data",
    out_dir: str = "./runs",
    device: str = "auto",
    skip_existing: bool = True,
) -> None:
    """JTT (Liu et al., 2021) on Multi-Shortcut MNIST, same procedure as phase1.cli jtt, plus the per-cue
    readout. Same data, cal split and test set as `stop` / `track2` for each seed."""
    device = pick_device(device)
    ts = [int(v) for v in t_grid.split(",") if v.strip()]
    ups = [int(v) for v in up_weights.split(",") if v.strip()]
    folder = run_dir(out_dir, num_cues, train_corr, color_severity, noise_std) / "baselines"
    folder.mkdir(parents=True, exist_ok=True)
    for seed in _parse_seeds(seeds):
        log_file = folder / f"jtt_seed{seed}.json"
        if skip_existing and log_file.exists():
            typer.echo(f"[jtt] seed {seed}: {log_file} exists, skipping (--no-skip-existing to rerun)")
            continue
        set_seed(seed)
        train_set, cal_set, test_set = mc.load(data_dir, seed, train_corr=train_corr, severity=color_severity,
                                               noise_std=noise_std, num_cues=num_cues)
        _, stop_loader = split_cal_dataset(cal_set, seed=seed)
        test_loader = DataLoader(test_set, batch_size=256, shuffle=False)
        typer.echo(f"[jtt] seed {seed}: {len(ts) * len(ups)} stage-2 runs of {epochs} epochs on {device} ...")
        res = run_jtt(lambda: ShortcutCNN(num_classes=mc.NUM_CLASSES), train_set, stop_loader,
                      t_grid=ts, up_weights=ups, epochs=epochs, lr=lr, seed=seed, device=device)
        metrics = evaluate_model(res["model"], test_loader, device=device)
        cues = cue_readout(mc.cue_info(test_set), metrics["per_example_correct"])
        record = {
            "phase": 2, "seed": seed, "device": device, "env": environment_info(device),
            "data": {"dataset": "multicue_mnist", "name": mc.NAME, "cues": list(mc.cue_info(test_set)["cue_names"]),
                     "train_corr": train_corr, "severity": color_severity, "noise_std": noise_std,
                     "fingerprint": mc.data_fingerprint(train_set, cal_set, test_set)},
            "settings": {"t_grid": ts, "up_weights": ups, "epochs": epochs, "lr": lr},
            "results": [{"method": "jtt", "family": "all_tracks_reference", "supervision": "group_labels_reference",
                         "rule": "group_labeled_wga", "seed": seed, "meta": res["meta"], **res["extra"],
                         **cues, **metrics}],
        }
        log_file.write_text(json.dumps(record, indent=2), encoding="utf-8")
        sel = res["extra"]["selected"]
        typer.echo(f"JTT seed {seed}: T={sel['T']} up_weight={sel['up_weight']} epoch={sel['epoch']} | "
                   f"acc={metrics['overall_acc']:.3f} wga={metrics['wga']:.3f} clean={cues['clean_acc']:.3f} | "
                   f"cue gaps (pts): {_gaps_str(cues['cue_gaps'])}")
        typer.echo(f"Saved {log_file}")


if __name__ == "__main__":
    app()