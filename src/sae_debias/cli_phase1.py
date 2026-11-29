"""Phase 1 CLI entry point.

Examples:
  python -m sae_debias.cli_phase1 run --budget 16 --seed 0
  python -m sae_debias.cli_phase1 stop --seed 0
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.utils.data import DataLoader
import typer

from sae_debias.data import NUM_CLASSES, load_colored_mnist
from sae_debias.eval import evaluate_model
from sae_debias.model import ShortcutCNN, hidden_activations
from sae_debias.pruning import (
    SCORERS,
    _as_keep,
    dcwp_pruning,
    magnitude_pruning,
    mistake_gradient_pruning,
    sae_guided_pruning,
)
from sae_debias.protocol import set_seed
from sae_debias.sae import train_topk_sae
from sae_debias.stopping import (
    DEFAULT_TOL,
    RULES,
    _budget_steps,
    iterative_prune_with_stopping,
    prune_along_ranking,
    ranking_from_scores,
    split_cal_dataset,
)
from sae_debias.train import train_erm

app = typer.Typer(help="Colored MNIST Track 1 experiments")

STOP_METHODS = ("sae_guided", "oneshot_gradient", "iterative_gradient", "dcwp", "magnitude", "random")
_RANDOM_SEED_OFFSET = 4000   # random-ranking control; distinct from data/split offsets


@app.callback()
def main() -> None:
    """Colored MNIST Track 1 experiment commands."""


def _setup(seed, epochs, lr, sae_latent_dim, sae_k, sae_epochs,
           train_corr, noise_std, cal_size, data_dir) -> SimpleNamespace:
    """Shared by `run` and `stop`: build data, train the ERM CNN, train the SAE."""
    set_seed(seed)
    device = ("cuda" if torch.cuda.is_available()
              else "mps" if torch.backends.mps.is_available()
              else "cpu")

    train_set, cal_set, test_set = load_colored_mnist(
        data_dir, seed, cal_size=cal_size, train_corr=train_corr, noise_std=noise_std)
    train_loader = DataLoader(train_set, batch_size=128, shuffle=True, num_workers=2)
    # Data lives in memory, so evaluation loaders need no worker processes.
    test_loader = DataLoader(test_set, batch_size=256, shuffle=False, num_workers=0)

    model, train_info = train_erm(ShortcutCNN(num_classes=NUM_CLASSES), train_loader,
                                  epochs=epochs, lr=lr, device=device)
    baseline = evaluate_model(model, test_loader, device=device)

    sae_loader = DataLoader(train_set, batch_size=256, shuffle=False, num_workers=0)
    activations, _, _ = hidden_activations(model, sae_loader, device=device, max_batches=40)
    sae, sae_info = train_topk_sae(
        activations,
        latent_dim=sae_latent_dim,
        k=sae_k,
        epochs=sae_epochs,
        lr=1e-3,
        seed=seed,
        device=device,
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
        sae_info={"latent_dim": sae_latent_dim, "k": sae_k, "epochs": sae_epochs,
                  "lr": 1e-3, "history": sae_info["history"]},
        data_info={"label": "digit < 5", "train_corr": train_corr, "test_corr": 0.10,
                   "noise_std": noise_std, "cal_size": cal_size},
    )


def _fresh_copy(ctx: SimpleNamespace) -> ShortcutCNN:
    candidate = ShortcutCNN(num_classes=NUM_CLASSES)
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
    train_corr: float = 0.98,
    noise_std: float = 0.3,
    cal_size: int = 10_000,
    data_dir: str = "./data",
    out_dir: str = "./runs",
) -> None:
    """Fixed-budget Track 1 pruning: every method prunes exactly `budget` neurons."""
    ctx = _setup(seed, epochs, lr, sae_latent_dim, sae_k, sae_epochs,
                 train_corr, noise_std, cal_size, data_dir)
    device = ctx.device
    cal_loader = DataLoader(ctx.cal_set, batch_size=256, shuffle=False, num_workers=0)
    sae = ctx.sae

    methods = {
        "sae_guided": lambda m: sae_guided_pruning(m, cal_loader, budget, sae=sae, device=device),
        "oneshot_gradient": lambda m: mistake_gradient_pruning(m, cal_loader, budget, device=device),
        "iterative_gradient": lambda m: mistake_gradient_pruning(m, cal_loader, budget, device=device, iterative=True, step_size=4),
        "dcwp": lambda m: dcwp_pruning(m, cal_loader, budget, device=device),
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
    step_size: int = 4,
    max_budget: int = 64,
    patience: int = 2,
    epochs: int = 20,
    lr: float = 1e-3,
    sae_latent_dim: int = 512,
    sae_k: int = 16,
    sae_epochs: int = 30,
    train_corr: float = 0.98,
    noise_std: float = 0.3,
    cal_size: int = 10_000,
    data_dir: str = "./data",
    out_dir: str = "./runs",
) -> None:
    """Label-free stopping rules for Track 1 pruning.

    Cal is split into a score half (ranks neurons) and a stop half (judges the
    rules). Each method x rule is evaluated on test at the k where the rule
    stopped. A test-set sweep over every k is also logged per method; its best
    k ("oracle") uses test group labels and is a reference only, never used to
    choose anything. "random" is a random-ranking control.
    """
    rule_list = _parse_list(rules, RULES, "rules")
    method_list = _parse_list(methods, STOP_METHODS, "methods")

    ctx = _setup(seed, epochs, lr, sae_latent_dim, sae_k, sae_epochs,
                 train_corr, noise_std, cal_size, data_dir)
    device = ctx.device
    score_loader, stop_loader = split_cal_dataset(ctx.cal_set, seed=seed)
    hidden_dim = ctx.model.hidden.out_features
    ks = [0] + _budget_steps(step_size, max_budget, hidden_dim)
    base_acc = ctx.baseline["overall_acc"]
    settings = dict(step_size=step_size, max_budget=max_budget, patience=patience, device=device)

    summaries, results = [], []
    for name in method_list:
        # 1. Fixed pruning order (best first) for this method, scored on the score half.
        iterative_fixed = None
        scores = None
        if name == "iterative_gradient":
            iterative_fixed = iterative_prune_with_stopping(
                _fresh_copy(ctx), score_loader, stop_loader, "fixed", **settings)
            order = iterative_fixed["extra"]["pruned_indices"]   # pick order; prefixes = pruned sets
        else:
            if name == "random":
                gen = torch.Generator().manual_seed(seed + _RANDOM_SEED_OFFSET)
                scores = torch.rand(hidden_dim, generator=gen)
            else:
                scores = SCORERS[name](_fresh_copy(ctx), score_loader, device, sae=ctx.sae)
            order = ranking_from_scores(scores)

        # 2. Test sweep over every budget k (reference only: uses test group labels).
        sweep_model = _fresh_copy(ctx)
        sweep = []
        for k in ks:
            if k == 0:
                sweep_model.clear_hidden_mask()
            else:
                sweep_model.set_hidden_mask(_as_keep(sweep_model, order[:k]))
            m = evaluate_model(sweep_model, ctx.test_loader, device=device, baseline_clean_acc=base_acc)
            sweep.append({"k": k, "overall_acc": m["overall_acc"], "wga": m["wga"],
                          "group_accs": m["group_accs"], "clean_acc_drop": m["clean_acc_drop"]})
        oracle = max(sweep, key=lambda r: r["wga"])
        summaries.append({
            "method": name,
            "order": list(order),
            "test_sweep": sweep,
            "oracle_k": oracle["k"],
            "oracle_wga": oracle["wga"],
            "oracle_note": "Best k by TEST worst-group accuracy (uses group labels). Reference only.",
        })

        # 3. Each stopping rule, judged on the stop half only.
        for rule in rule_list:
            if name == "iterative_gradient":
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
                **metrics,
            })

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    record = {
        "seed": seed,
        "device": device,
        "baseline": ctx.baseline,
        "train_info": ctx.train_info,
        "sae_info": ctx.sae_info,
        "data": ctx.data_info,
        "split_sizes": {"train": len(ctx.train_set), "cal": len(ctx.cal_set),
                        "score": len(score_loader.dataset), "stop": len(stop_loader.dataset),
                        "test": len(ctx.test_set)},
        "settings": {"rules": rule_list, "methods": method_list, "step_size": step_size,
                     "max_budget": max_budget, "patience": patience, "tol": DEFAULT_TOL},
        "methods": summaries,
        "results": results,
    }
    log_file = out_path / f"stop_seed{seed}.json"
    log_file.write_text(json.dumps(record, indent=2), encoding="utf-8")

    b = ctx.baseline
    typer.echo(f"Unedited: test acc={b['overall_acc']:.3f} wga={b['wga']:.3f}")
    typer.echo(f"{'method':<19}{'rule':<22}{'k':>4}{'acc':>8}{'wga':>8}   {'oracle k':>8}{'wga':>7}")
    oracle_by_method = {s["method"]: s for s in summaries}
    for r in results:
        o = oracle_by_method[r["method"]]
        typer.echo(f"{r['method']:<19}{r['rule']:<22}{r['stopped_k']:>4}{r['overall_acc']:>8.3f}"
                   f"{r['wga']:>8.3f}   {o['oracle_k']:>8}{o['oracle_wga']:>7.3f}")
    typer.echo(f"Saved {log_file}")


if __name__ == "__main__":
    app()
