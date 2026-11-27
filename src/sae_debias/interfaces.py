"""Shared method contract for pruning, direction projection, and debiasing baselines."""

from typing import Any


def make_result(
    model: Any,
    track: str,
    method: str,
    budget: int,
    wall_clock_sec: float,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a standard output dictionary returned by every intervention or baseline method.

    Every method in the repo should follow this signature:
        run_method(model, cal_loader, budget, **kwargs) -> dict

    Args:
        model: The edited model ready to be passed directly into `evaluate_model()`.
            For weight-edited methods (pruning or folded projection), no SAE should be
            required during inference unless `extra` explicitly notes hook overhead.
        track: Which experimental family this run belongs to, such as
            `"pruning"`, `"projection"`, or `"debiasing"`.
        method: Short identifier for the specific method, such as
            `"sae_neuron_prune"`, `"direct_grad_prune"`, `"iterative_grad_prune"`,
            `"sae_qr_proj"`, `"mistake_pca_proj"`, `"jtt"`, `"dfr"`, `"leace"`, or `"dcwp"`.
        budget: How strong the edit is—for example, the number of neurons removed in
            Track 1 or the number of directions projected out in Track 2.
        wall_clock_sec: How many seconds the intervention/fitting step itself took.
        extra: Optional dictionary for method-specific notes (for example, stopping-rule
            trigger step, single-vs-joint effect estimates, or hook overhead flags).

    Returns:
        A uniform dictionary so the experiment runner can log and evaluate all methods
        the exact same way.
    """
    # Validate track names early so typos are caught before a long multi-seed run starts.
    allowed_tracks = {"pruning", "projection", "debiasing"}
    if track not in allowed_tracks:
        raise ValueError(f"Unknown track '{track}'. Expected one of {sorted(allowed_tracks)}.")

    # Guard against negative budgets so sweep loops fail loudly on invalid configs.
    if budget < 0:
        raise ValueError(f"Budget must be non-negative, got {budget}.")

    return {
        "model": model,
        "track": track,
        "method": method,
        "budget": budget,
        "wall_clock_sec": float(wall_clock_sec),
        "extra": extra or {},
    }