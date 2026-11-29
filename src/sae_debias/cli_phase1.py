"""Phase 1 CLI entry point.

Example:
  python -m sae_debias.cli_phase1 run --budget 16 --seed 0
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
import typer

from sae_debias.data import load_colored_mnist
from sae_debias.eval import evaluate_model
from sae_debias.model import ShortcutCNN, hidden_activations
from sae_debias.pruning import (
    dcwp_pruning,
    magnitude_pruning,
    mistake_gradient_pruning,
    sae_guided_pruning,
)
from sae_debias.protocol import set_seed
from sae_debias.sae import train_topk_sae
from sae_debias.train import train_erm

app = typer.Typer(help="Colored MNIST Track 1 experiments")


@app.callback()
def main() -> None:
    """Colored MNIST Track 1 experiment commands."""


@app.command("run")
def run(
    budget: int = 16,
    seed: int = 0,
    epochs: int = 20,
    lr: float = 1e-3,
    sae_latent_dim: int = 512,
    sae_k: int = 16,
    sae_epochs: int = 30,
    data_dir: str = "./data",
    out_dir: str = "./runs",
) -> None:
    set_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_set, test_set = load_colored_mnist(data_dir, seed)
    train_loader = DataLoader(train_set, batch_size=128, shuffle=True, num_workers=2)
    test_loader = DataLoader(test_set, batch_size=256, shuffle=False, num_workers=2)
    cal_loader = DataLoader(train_set, batch_size=256, shuffle=False, num_workers=2)

    model, train_info = train_erm(ShortcutCNN(), train_loader, epochs=epochs, lr=lr, device=device)
    baseline = evaluate_model(model, test_loader, device=device)

    activations, _, _ = hidden_activations(model, cal_loader, device=device, max_batches=40)
    sae, sae_info = train_topk_sae(
        activations,
        latent_dim=sae_latent_dim,
        k=sae_k,
        epochs=sae_epochs,
        lr=1e-3,
        seed=seed,
        device=device,
    )

    methods = {
        "sae_guided": lambda m: sae_guided_pruning(m, cal_loader, budget, sae=sae, device=device),
        "oneshot_gradient": lambda m: mistake_gradient_pruning(m, cal_loader, budget, device=device),
        "iterative_gradient": lambda m: mistake_gradient_pruning(m, cal_loader, budget, device=device, iterative=True, step_size=4),
        "dcwp": lambda m: dcwp_pruning(m, cal_loader, budget, device=device),
        "magnitude": lambda m: magnitude_pruning(m, cal_loader, budget, device=device),
    }

    records = []
    for name, edit in methods.items():
        candidate = ShortcutCNN()
        candidate.load_state_dict(model.state_dict())
        candidate.to(device)
        result = edit(candidate)
        metrics = evaluate_model(candidate, test_loader, device=device,
                                 baseline_clean_acc=baseline["overall_acc"])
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
        "baseline": baseline,
        "train_info": train_info,
        "sae_info": {"latent_dim": sae_latent_dim, "k": sae_k, "epochs": sae_epochs,
                     "lr": 1e-3, "history": sae_info["history"]},
        "methods": records,
    }
    log_file = out_path / f"track1_seed{seed}_budget{budget}.json"
    log_file.write_text(json.dumps(record, indent=2), encoding="utf-8")
    typer.echo(f"Saved {log_file}")


if __name__ == "__main__":
    app()
