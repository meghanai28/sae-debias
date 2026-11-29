"""Statistical protocol helpers: fixed seeds and paired bootstrap confidence intervals."""

import random
import numpy as np
import torch

# Fixed seed list shared across experiments so runs are reproducible across teammates.
SEEDS: list[int] = [0, 1, 2, 3, 4, 5, 6, 7]


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for a single run.

    On CUDA also makes cuDNN deterministic, so two commands with the same seed train the
    same model (e.g. the ERM model shared by `stop` and `track2`). No effect on MPS/CPU,
    which are already run-to-run deterministic here.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def paired_bootstrap_ci(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    n_resamples: int = 10_000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Compute a paired bootstrap confidence interval for the mean difference `(scores_a - scores_b)`.

    Both `scores_a` and `scores_b` must have the same length and be aligned on the same
    items (for example, per-example 0/1 correctness arrays or per-seed WGA scores).

    Args:
        scores_a: 1D array of scores for Method A.
        scores_b: 1D array of scores for Method B.
        n_resamples: Number of bootstrap draws (10,000 is standard and fast in NumPy).
        alpha: Significance level (`0.05` gives a 95% confidence interval).
        seed: Random seed for the bootstrap generator.

    Returns:
        Tuple `(mean_diff, ci_low, ci_high)` where positive values favor Method A.
    """
    a = np.asarray(scores_a, dtype=float)
    b = np.asarray(scores_b, dtype=float)

    if a.shape != b.shape or a.ndim != 1 or len(a) == 0:
        raise ValueError("`scores_a` and `scores_b` must be non-empty 1D arrays of equal length.")

    # Pairing matters: we subtract `b` from `a` per item before resampling indices.
    diffs = a - b
    rng = np.random.default_rng(seed)

    # Sample `n_resamples` bootstrap datasets with replacement of size `len(diffs)`.
    sample_indices = rng.integers(0, len(diffs), size=(n_resamples, len(diffs)))
    boot_means = diffs[sample_indices].mean(axis=1)

    lower_percentile = 100.0 * (alpha / 2.0)
    upper_percentile = 100.0 * (1.0 - alpha / 2.0)
    ci_low, ci_high = np.percentile(boot_means, [lower_percentile, upper_percentile])

    return float(diffs.mean()), float(ci_low), float(ci_high)