"""Core package for the sae-debias experiments (Phase 0 shared harness)."""

from sae_debias.core.eval import evaluate_model
from sae_debias.core.interfaces import make_result
from sae_debias.core.protocol import SEEDS, paired_bootstrap_ci

# Expose the main shared utilities at the package root for convenience.
__all__ = [
    "SEEDS",
    "evaluate_model",
    "make_result",
    "paired_bootstrap_ci",
]