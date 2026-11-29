"""
Shared method interface for Track 1 (Neuron Pruning), Track 2 (Direction
Projection & Debiasing), retraining/head-tuning baselines (e.g., AFR,
NeuronTune), concept-labeled baselines (e.g., LEACE), and external reference
baselines (e.g., JTT, DFR).

All methods accept (model, cal_loader, budget) as their primary positional/
keyword contract and may accept optional extra arguments (such as a separate
reweighting/validation loader or head-tuning hyperparameters) with safe
defaults so callers can invoke every method uniformly.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Iterable, Literal, Optional, TypedDict

BaselineKind = Literal[
    "track1_pruning",
    "track2_projection",
    "head_retrain_or_tune",
    "concept_oracle",
    "reference",
]


class MethodMeta(TypedDict, total=False):
    """Provenance and supervision metadata for fair table/reporting grouping."""

    method_name: str
    kind: BaselineKind
    uses_group_labels: bool       # True for group-balanced/supervised methods (e.g., DFR)
    uses_concept_labels: bool     # True when target concept/direction labels are given (e.g., LEACE)
    modifies_backbone: bool       # False for pure last-layer / head retraining (e.g., AFR)
    refits_head: bool             # True when classifier head is retrained/tuned (e.g., AFR, NeuronTune)
    is_reference_row: bool        # True for external reference rows (e.g., JTT, DFR)
    notes: str                    # Extra details (e.g., error upweighting factor, rank, edit -> AFR)


class MethodResult(TypedDict, total=False):
    """Standardized return dictionary produced by every debiasing/pruning method."""

    model: Any                    # Edited or retrained model (or reference handle)
    budget_used: Any              # Actual neurons pruned, rank/directions edited, or step budget used
    meta: MethodMeta              # Supervision, backbone/head edit flags, and notes
    extra: Dict[str, Any]         # Optional method-specific diagnostics (loss history, masks, etc.)


DebiasMethodFn = Callable[..., MethodResult]


def make_result(
    model: Any,
    budget_used: Any,
    *,
    method_name: str,
    kind: BaselineKind,
    uses_group_labels: bool = False,
    uses_concept_labels: bool = False,
    modifies_backbone: bool = True,
    refits_head: bool = False,
    is_reference_row: bool = False,
    notes: str = "",
    extra: Optional[Dict[str, Any]] = None,
) -> MethodResult:
    """Construct a standardized result dict across all tracks and baselines.

    Examples:
      - Track 1 pruning (SAE neuron deletion, direct mistake-gradient pruning,
        DCWP, Magnitude L2): kind="track1_pruning", modifies_backbone=True
      - Track 2 direction edits (SAE projection, Mistake-PCA, mean-diff):
        kind="track2_projection", modifies_backbone=True
      - Retraining / head-tuning baselines (AFR, NeuronTune):
        kind="head_retrain_or_tune", refits_head=True,
        modifies_backbone=False for pure head reweighting (AFR) or True if
        suppressing internal dimensions/layers before head tuning (NeuronTune)
      - Concept-labeled / oracle baselines (LEACE):
        kind="concept_oracle", uses_concept_labels=True
      - External reference baselines (JTT, DFR):
        kind="reference", is_reference_row=True, uses_group_labels=True for DFR
    """
    meta: MethodMeta = {
        "method_name": method_name,
        "kind": kind,
        "uses_group_labels": uses_group_labels,
        "uses_concept_labels": uses_concept_labels,
        "modifies_backbone": modifies_backbone,
        "refits_head": refits_head,
        "is_reference_row": is_reference_row,
        "notes": notes,
    }
    result: MethodResult = {
        "model": model,
        "budget_used": budget_used,
        "meta": meta,
    }
    if extra is not None:
        result["extra"] = extra
    return result


def run_method(
    method_fn: DebiasMethodFn,
    model: Any,
    cal_loader: Iterable[Any],
    budget: Any,
    **kwargs: Any,
) -> MethodResult:
    """Execute a method under the shared (model, cal_loader, budget) interface.

    Optional kwargs (such as `reweight_loader` for AFR or `head_epochs` for
    NeuronTune) pass through cleanly without changing the base signature.
    """
    return method_fn(model, cal_loader, budget, **kwargs)