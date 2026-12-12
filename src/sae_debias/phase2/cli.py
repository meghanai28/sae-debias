"""Phase 2 CLI: Multi-Shortcut MNIST (LfF setup, 5 disjoint cue types).

Examples (run from the repo root):
  python -m sae_debias.phase2.cli train-erm --seed 0      # train + cache ERM, print per-cue table
  python -m sae_debias.phase2.cli stop --seeds 0          # Track 1: pruning + stopping rules
  python -m sae_debias.phase2.cli stop --seeds 0-7        # all seeds
  python -m sae_debias.phase2.cli summarize --train-corr 0.995   # report + figures from all seeds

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
from torch.utils.data import DataLoader, Subset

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

app = typer.Typer(help="Multi-Shortcut MNIST (Phase 2) experiments")

# Same as phase1.cli (DCWP is disabled there too; "random" is the control).
STOP_METHODS = ("sae_guided", "oneshot_gradient", "iterative_gradient", "magnitude", "random")
_RANDOM_SEED_OFFSET = 4000   # same as phase1.cli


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


MISTAKE_FILTERS = ("all", "cue", "confident")


def filter_score_loader(model, score_loader, mode: str, device, confident_frac: float = 0.5):
    """Keep every correctly classified score-half image, but only SOME of the mistakes.

    The scorers find mistakes themselves (pred != y), so giving them this smaller loader changes
    which mistakes guide the ranking and nothing else. The stop half and test set are untouched.
      all        no filtering (the original method)
      cue        drop mistakes on clean images (uses whether an image has a cue: a diagnostic)
      confident  keep only the most confident `confident_frac` of mistakes (label-free)
    """
    if mode == "all":
        return score_loader, {"mode": "all"}
    model.eval()
    mistakes, conf = [], []
    with torch.no_grad():
        for x, y, _ in score_loader:
            probs = torch.softmax(model(x.to(device)), dim=-1).cpu()
            mistakes.append(probs.argmax(-1) != y)
            conf.append(probs.max(-1).values)
    mistakes, conf = torch.cat(mistakes), torch.cat(conf)

    if mode == "cue":
        has_cue = mc.cue_info(score_loader.dataset)["slices"] != 0
        keep_mistake = mistakes & has_cue
        threshold = None
    elif mode == "confident":
        threshold = float(torch.quantile(conf[mistakes], 1 - confident_frac)) if mistakes.any() else 1.0
        keep_mistake = mistakes & (conf >= threshold)
    else:
        raise ValueError(f"unknown mistake filter {mode!r}; choose from {MISTAKE_FILTERS}")

    keep = (~mistakes) | keep_mistake
    if not keep_mistake.any():
        raise RuntimeError(f"mistake filter {mode!r} kept no mistakes; nothing for the scorers to use")
    subset = Subset(score_loader.dataset, torch.nonzero(keep).flatten().tolist())
    loader = DataLoader(subset, batch_size=score_loader.batch_size, shuffle=False)
    stats = {"mode": mode, "confident_frac": confident_frac if mode == "confident" else None,
             "confidence_threshold": threshold,
             "n_score_images": int(len(score_loader.dataset)), "n_kept_images": int(keep.sum()),
             "n_mistakes_before": int(mistakes.sum()), "n_mistakes_kept": int(keep_mistake.sum()),
             "mean_conf_all_mistakes": round(float(conf[mistakes].mean()), 4) if mistakes.any() else None,
             "mean_conf_kept_mistakes": round(float(conf[keep_mistake].mean()), 4)}
    return loader, stats


def track1_folder(out_dir, num_cues, train_corr, severity, noise_std, clean_train, mistake_filter="all",
                  confident_frac=0.5) -> Path:
    """track1/ for the original runs; track1_filter-<mode>/ for filtered runs (never overwrites)."""
    name = "track1"
    if mistake_filter == "cue":
        name = "track1_filter-cue"
    elif mistake_filter == "confident":
        name = f"track1_filter-confident{confident_frac}"
    return run_dir(out_dir, num_cues, train_corr, severity, noise_std, clean_train) / name


def _gaps_str(gaps: dict) -> str:
    return " ".join(f"{c[:4]}{100 * g:+6.1f}" for c, g in gaps.items())


def run_dir(out_dir: str, num_cues: int, train_corr: float, severity: int, noise_std: float,
            clean_train: bool = True) -> Path:
    suffix = "" if clean_train else "_nocleantrain"
    path = Path(out_dir) / f"phase2_k{num_cues}_corr{train_corr}_sev{severity}_noise{noise_std}{suffix}"
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_or_train_erm(*, seed, num_cues, train_corr, severity, noise_std, epochs, lr, data_dir, out_dir,
                      device, clean_train=True, force=False):
    """Return (model, report, (train, cal, test)). Trains only if no cached checkpoint exists."""
    set_seed(seed)
    train_set, cal_set, test_set = mc.load(data_dir, seed, train_corr=train_corr, severity=severity,
                                           noise_std=noise_std, num_cues=num_cues, clean_in_train=clean_train)
    folder = run_dir(out_dir, num_cues, train_corr, severity, noise_std, clean_train)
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
        "clean_in_train": clean_train,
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
    clean_train: bool = typer.Option(True, help="--no-clean-train: every training image gets a cue (test keeps clean)"),
    force: bool = False,
) -> None:
    """Train (or load cached) ERM for one seed and print per-cue shortcut strength."""
    device = pick_device(device)
    _, r, _ = load_or_train_erm(seed=seed, num_cues=num_cues, train_corr=train_corr, severity=color_severity,
                                noise_std=noise_std, epochs=epochs, lr=lr, data_dir=data_dir,
                                out_dir=out_dir, device=device, clean_train=clean_train, force=force)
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
                   sae_recipe, sae_rule, data_dir, out_dir, device, clean_train=True,
                   mistake_filter="all", confident_frac=0.5) -> Path:
    model, erm_report, (train_set, cal_set, test_set) = load_or_train_erm(
        seed=seed, num_cues=num_cues, train_corr=train_corr, severity=severity, noise_std=noise_std,
        epochs=epochs, lr=lr, data_dir=data_dir, out_dir=out_dir, device=device, clean_train=clean_train)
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
    full_score_loader = score_loader
    score_loader, filter_stats = filter_score_loader(model, full_score_loader, mistake_filter, device,
                                                     confident_frac=confident_frac)
    if mistake_filter != "all":
        typer.echo(f"[stop] seed {seed}: mistake filter '{mistake_filter}' kept "
                   f"{filter_stats['n_mistakes_kept']}/{filter_stats['n_mistakes_before']} score-half mistakes")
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

    folder = track1_folder(out_dir, num_cues, train_corr, severity, noise_std, clean_train,
                           mistake_filter, confident_frac)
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
                 "severity": severity, "noise_std": noise_std, "cal_size": len(cal_set), "clean_in_train": clean_train,
                 "fingerprint": mc.data_fingerprint(train_set, cal_set, test_set)},
        "split_sizes": {"train": len(train_set), "cal": len(cal_set), "score": len(score_loader.dataset),
                        "stop": len(stop_loader.dataset), "test": len(test_set)},
        "score_half_mistake_mix": mistake_mix(model, full_score_loader, mc.cue_info(full_score_loader.dataset),
                                              device),
        "mistake_filter": filter_stats,
        "filtered_mistake_mix": mistake_mix(model, score_loader, mc.cue_info(score_loader.dataset), device),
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
    if mistake_filter != "all":
        typer.echo(f"Mistakes the scorers saw after filter '{mistake_filter}': {record['filtered_mistake_mix']}")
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
    clean_train: bool = typer.Option(True, help="--no-clean-train: every training image gets a cue (test keeps clean)"),
    skip_existing: bool = True,
    mistake_filter: str = typer.Option("all", help="which calibration mistakes guide the scoring: "
                                       "all (original) | cue (drop clean-image mistakes) | confident (label-free)"),
    confident_frac: float = typer.Option(0.5, help="with --mistake-filter confident: share of mistakes kept"),
) -> None:
    """Track 1 on Multi-Shortcut MNIST: every method x every stopping rule, cross-layer units,
    plus a per-cue test sweep. Same defaults and procedure as phase1.cli stop."""
    rule_list = _parse_list(rules, RULES, "rules")
    method_list = _parse_list(methods, STOP_METHODS, "methods")
    try:
        layers = parse_layers(prune_layers)
    except ValueError as e:
        raise typer.BadParameter(str(e))
    if mistake_filter not in MISTAKE_FILTERS:
        raise typer.BadParameter(f"--mistake-filter must be one of {list(MISTAKE_FILTERS)}")
    if not 0 < confident_frac <= 1:
        raise typer.BadParameter("--confident-frac must be in (0, 1]")
    device = pick_device(device)
    for seed in _parse_seeds(seeds):
        target = (track1_folder(out_dir, num_cues, train_corr, color_severity, noise_std, clean_train,
                                mistake_filter, confident_frac) / f"stop_seed{seed}.json")
        if skip_existing and target.exists():
            typer.echo(f"[stop] seed {seed}: {target} exists, skipping (--no-skip-existing to rerun)")
            continue
        _stop_one_seed(seed=seed, rule_list=rule_list, method_list=method_list, layers=layers,
                       layer_controls=layer_controls, step_size=step_size, max_budget=max_budget,
                       patience=patience, num_cues=num_cues, train_corr=train_corr, severity=color_severity,
                       noise_std=noise_std, epochs=epochs, lr=lr, sae_latent_dim=sae_latent_dim, sae_k=sae_k,
                       sae_epochs=sae_epochs, sae_recipe=sae_recipe, sae_rule=sae_rule, data_dir=data_dir,
                       out_dir=out_dir, device=device, clean_train=clean_train,
                       mistake_filter=mistake_filter, confident_frac=confident_frac)


@app.command("summarize")
def summarize_cmd(
    runs_dir: str = typer.Option("", help="Folder with stop_seed*.json (default: from the settings below)"),
    out: str = typer.Option("", help="Output folder (default: <runs folder>/summary)"),
    num_cues: int = 5,
    train_corr: float = 0.98,
    color_severity: int = 4,
    noise_std: float = 0.0,
    clean_train: bool = True,
    out_dir: str = "./runs",
) -> None:
    """Combine all seeds into summary.md (tables + findings), summary_rows.csv and 4 figures."""
    from sae_debias.phase2.summarize import summarize

    folder = Path(runs_dir) if runs_dir else run_dir(out_dir, num_cues, train_corr, color_severity, noise_std,
                                                     clean_train) / "track1"
    summarize(str(folder), out or None)
    target = Path(out) if out else folder / "summary"
    typer.echo(f"Saved {target}/summary.md, summary_rows.csv and fig1-fig4 PNGs")


if __name__ == "__main__":
    app()