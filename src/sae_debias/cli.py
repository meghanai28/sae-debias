"""Command-line entry point for Phase 0 verification and future experiment commands."""

import json
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import typer

from sae_debias.core.device import pick_device
from sae_debias.core.eval import evaluate_model
from sae_debias.core.protocol import set_seed

# Create the main Typer CLI application.
app = typer.Typer(help="CLI for sae-debias experiments.")
@app.command("info")

def info() -> None:
    """Print basic package info."""
    typer.echo("sae-debias Phase 0 CLI ready.")


@app.command("smoke-test")
def smoke_test(
    out_dir: str = "./runs/phase0",
    seed: int = 0,
    device: str = "auto",
) -> None:
    """Run a fast end-to-end check of `evaluate_model()` and JSONL log writing.

    Uses synthetic 4-group data so you can confirm your environment and package
    installation work before starting Phase 1. On Colab with Drive mounted, pass
    `--out-dir /content/drive/MyDrive/sae-debias-runs` to check the Drive path too.
    """
    set_seed(seed)
    device = pick_device(device)

    # Tiny dummy linear model and synthetic `(x, y, g)` batches for fast verification.
    model = nn.Linear(16, 2).to(device)
    x = torch.randn(256, 16)
    y = torch.randint(0, 2, (256,))
    g = torch.randint(0, 4, (256,))
    loader = DataLoader(TensorDataset(x, y, g), batch_size=32, shuffle=False)

    # Score the dummy model using the exact shared evaluation harness.
    metrics = evaluate_model(model, loader, device=device)

    # Ensure the output folder exists (including Google Drive folders when mounted).
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    log_file = out_path / "phase0_smoke_test.jsonl"

    # Append one JSON object per line (`.jsonl`) so logs are easy to stream and parse later.
    record = {"seed": seed, "device": device, **metrics}
    with log_file.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")

    typer.echo(
        f"Smoke test passed on {device} | "
        f"overall_acc={metrics['overall_acc']:.3f} | "
        f"wga={metrics['wga']:.3f} | "
        f"saved to {log_file}"
    )


if __name__ == "__main__":
    app()