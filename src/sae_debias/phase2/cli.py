"""Phase 2 CLI: Multi-Shortcut MNIST.

Step 3 (this file so far): train the ERM baseline once per seed, cache it, and
report per-cue shortcut strength.

  python -m sae_debias.phase2.cli train-erm --seed 0
  python -m sae_debias.phase2.cli train-erm --seed 0 --force   # retrain even if cached
  python -m sae_debias.phase2.cli train-erm --seed 0 --ten-class  # 10-class variant

Why cache? Every Track 1 method and every budget k starts from the SAME trained
ERM model. Phase 1 retrained it inside every (seed, budget) call, which wastes
time and, worse, means "budget 8" and "budget 32" were pruning slightly different
models (you can see this in Phase 1's logs: seed 0 baselines differ across files).
Training once per seed makes budgets directly comparable.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch
import typer
from torch.utils.data import DataLoader

from sae_debias.core.eval import evaluate_model
from sae_debias.core.protocol import set_seed
from sae_debias.datasets.multicue_mnist import data_fingerprint, load_multicue_mnist
from sae_debias.models.cnn import ShortcutCNN
from sae_debias.models.train import train_erm

app = typer.Typer(help="Multi-Shortcut MNIST (Phase 2) experiments")


def pick_device(device: str) -> str:
    if device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():  # Apple Silicon GPU
        return "mps"
    return "cpu"


def make_loaders(train_set, cal_set, test_set):
    return (
        DataLoader(train_set, batch_size=128, shuffle=True),
        DataLoader(cal_set, batch_size=256, shuffle=False),
        DataLoader(test_set, batch_size=512, shuffle=False),
    )


def named_groups(dataset, group_accs: dict) -> dict:
    return {dataset.group_name(g): round(a, 4) for g, a in group_accs.items()}


def cue_gaps(named: dict, cue_names: list[str]) -> dict:
    """Shortcut strength per cue = aligned acc - conflicting acc. ~0 means the cue is ignored."""
    return {
        c: round(named[f"{c}_aligned"] - named[f"{c}_conflict"], 4)
        for c in cue_names
        if f"{c}_aligned" in named and f"{c}_conflict" in named
    }


def run_dir(out_dir: str, num_cues: int, rho: float, noise_std: float, binary: bool = True) -> Path:
    path = Path(out_dir) / f"phase2_{'bin' if binary else 'ten'}_k{num_cues}_rho{rho}_noise{noise_std}"
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_or_train_erm(*, seed, num_cues, rho, noise_std, epochs, lr, data_dir, out_dir, device, binary=True,
                      force=False):
    """Return (model, report, datasets). Trains only if no cached checkpoint exists."""
    set_seed(seed)
    train_set, cal_set, test_set = load_multicue_mnist(data_dir, seed=seed, num_cues=num_cues, rho_train=rho,
                                                       noise_std=noise_std, binary=binary)
    train_loader, cal_loader, test_loader = make_loaders(train_set, cal_set, test_set)

    folder = run_dir(out_dir, num_cues, rho, noise_std, binary)
    ckpt, report_path = folder / f"erm_seed{seed}.pt", folder / f"erm_seed{seed}.json"

    model = ShortcutCNN(num_classes=train_set.num_classes)
    if ckpt.exists() and report_path.exists() and not force:
        model.load_state_dict(torch.load(ckpt, map_location="cpu"))
        model.to(device)
        return model, json.loads(report_path.read_text()), (train_set, cal_set, test_set)

    start = time.perf_counter()
    model, train_info = train_erm(model, train_loader, epochs=epochs, lr=lr, device=device)
    train_sec = time.perf_counter() - start

    test = evaluate_model(model, test_loader, device=device)
    cal = evaluate_model(model, cal_loader, device=device)
    named = named_groups(test_set, test["group_accs"])

    report = {
        "seed": seed, "binary": binary, "num_cues": num_cues, "rho_train": rho, "noise_std": noise_std,
        "data_fingerprint": data_fingerprint(train_set, cal_set, test_set), "epochs": epochs, "lr": lr,
        "device": device, "train_sec": round(train_sec, 1),
        "test_overall_acc": test["overall_acc"],
        "test_wga": test["wga"],
        "test_group_accs": named,
        "cue_gaps": cue_gaps(named, test_set.cue_names),
        "clean_acc": named.get("clean"),
        "cal_acc": cal["overall_acc"],
        "cal_num_mistakes": int(round((1 - cal["overall_acc"]) * cal["num_examples"])),
        "history": train_info["history"],
        "test_per_example_correct": test["per_example_correct"],
    }
    torch.save(model.state_dict(), ckpt)
    report_path.write_text(json.dumps(report, indent=2))
    return model, report, (train_set, cal_set, test_set)


@app.callback()
def main() -> None:
    """Multi-Shortcut MNIST experiment commands."""


@app.command("train-erm")
def train_erm_cmd(
    seed: int = 0,
    num_cues: int = 5,
    rho: float = 0.98,
    noise_std: float = 0.3,
    epochs: int = 20,
    lr: float = 1e-3,
    data_dir: str = "./data",
    out_dir: str = "./runs",
    device: str = "auto",
    ten_class: bool = typer.Option(False, help="10-class labels instead of binary (1 = digit 0-4)"),
    force: bool = False,
) -> None:
    """Train (or load cached) ERM for one seed and print per-cue shortcut strength."""
    device = pick_device(device)
    _, r, _ = load_or_train_erm(seed=seed, num_cues=num_cues, rho=rho, noise_std=noise_std, epochs=epochs, lr=lr,
                                data_dir=data_dir, out_dir=out_dir, device=device,
                                binary=not ten_class, force=force)

    typer.echo(f"\nERM seed={seed}  device={r['device']}  train time={r['train_sec']}s")
    typer.echo(f"  overall acc  {r['test_overall_acc']:.3f}")
    typer.echo(f"  clean acc    {r['clean_acc']:.3f}   (no-cue images: real digit skill)")
    typer.echo(f"  WGA          {r['test_wga']:.3f}")
    typer.echo(f"  cal mistakes {r['cal_num_mistakes']}   (signal available to mistake-driven methods)")
    typer.echo("\n  cue        aligned  conflict   gap  (gap = how much the model relies on the cue)")
    for cue, gap in r["cue_gaps"].items():
        a, c = r["test_group_accs"][f"{cue}_aligned"], r["test_group_accs"][f"{cue}_conflict"]
        typer.echo(f"  {cue:<9}  {a:.3f}    {c:.3f}    {gap:+.3f}")


if __name__ == "__main__":
    app()