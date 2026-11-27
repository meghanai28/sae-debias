"""Core package for the sae-debias experiments (Phase 0 shared harness)."""

from sae_debias.eval import evaluate_model
from sae_debias.interfaces import make_result
from sae_debias.protocol import SEEDS, paired_bootstrap_ci

# Expose the main shared utilities at the package root for convenience.
__all__ = [
    "SEEDS",
    "evaluate_model",
    "make_result",
    "paired_bootstrap_ci",
]