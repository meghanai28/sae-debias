"""Track 1: unit pruning with label-free stopping rules.

Walks down a unit ranking in steps of `step_size`, checking a rule from
`sae_debias.core.stopping` on the held-out stop half after every step. Units can come
from several layers at once (`layers`, see track1.units); the default ("hidden",) prunes
hidden neurons only, exactly as before.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Union

import torch
from torch import nn

from sae_debias.core.interfaces import MethodResult, make_result
from sae_debias.core.stopping import (
    Rule,
    Trajectory,
    budget_steps,
    cal_metrics,
    check_stopping_rule,
    index_if_never_fired,
    require_fixed_order,
    resolve_tol,
    rule_name,
)
from sae_debias.track1.pruning import mistake_gradient_scores
from sae_debias.track1.units import apply_pruned, describe, total_units


def ranking_from_scores(scores: torch.Tensor) -> List[int]:
    """Neuron indices, highest score first; ties broken by index (stable)."""
    return torch.argsort(scores.detach().cpu(), descending=True, stable=True).tolist()


def prune_along_ranking(
    model: nn.Module,
    scores: torch.Tensor,
    stop_loader,
    rule: Rule = "balanced_acc_plateau",
    *,
    step_size: int = 4,
    max_budget: int = 64,
    tol: Optional[float] = None,
    patience: int = 2,
    device: Union[str, torch.device] = "cpu",
    method_name: str = "ranked_pruning",
    layers: Sequence[str] = ("hidden",),
) -> MethodResult:
    """Prune down a fixed ranking (from one-shot `scores`, higher = prune first),
    checking `rule` on `stop_loader` after every step.

    Compute `scores` on the UNMASKED model with the score half of cal, e.g.
    `SCORERS["sae_guided"](model, score_loader, device, sae=sae)`.
    """
    require_fixed_order(stop_loader)
    model = model.to(device)
    layers = tuple(layers)
    n_units = total_units(model, layers)
    if scores.numel() != n_units:
        raise ValueError(f"scores has {scores.numel()} entries; layers {layers} have {n_units} units")
    ranking = ranking_from_scores(scores)
    n_finite = int(torch.isfinite(scores).sum())          # -inf units (e.g. conv for SAE) are never pruned

    model.clear_masks()
    m0, base_correct = cal_metrics(model, stop_loader, device)
    trajectory: Trajectory = [{"k": 0, **m0}]

    stop_idx: Optional[int] = None
    for k in budget_steps(step_size, max_budget, n_finite):
        apply_pruned(model, ranking[:k], layers)
        mk, _ = cal_metrics(model, stop_loader, device, base_correct=base_correct)
        trajectory.append({"k": k, **mk})
        stop_idx = check_stopping_rule(trajectory, rule, tol=tol, patience=patience)
        if stop_idx is not None:
            break
    fired = stop_idx is not None
    if stop_idx is None:
        stop_idx = index_if_never_fired(trajectory, rule, tol)

    stopped_k = int(trajectory[stop_idx]["k"])
    pruned = ranking[:stopped_k]
    apply_pruned(model, pruned, layers)
    return _result(model, method_name, rule, tol, patience, step_size, max_budget,
                   stopped_k, fired, trajectory, list(pruned), layers)


def iterative_prune_with_stopping(
    model: nn.Module,
    score_loader,
    stop_loader,
    rule: Rule = "balanced_acc_plateau",
    *,
    scorer_fn: Callable[..., torch.Tensor] = mistake_gradient_scores,
    scorer_kwargs: Optional[Dict[str, Any]] = None,
    step_size: int = 4,
    max_budget: int = 64,
    tol: Optional[float] = None,
    patience: int = 2,
    device: Union[str, torch.device] = "cpu",
    method_name: str = "iterative_mistake_gradient",
    layers: Sequence[str] = ("hidden",),
) -> MethodResult:
    """Re-score the remaining neurons on `score_loader` (with the current mask
    applied) before every step; check `rule` on `stop_loader` after every step.
    """
    require_fixed_order(stop_loader)
    model = model.to(device)
    layers = tuple(layers)
    n_units = total_units(model, layers)
    scorer_kwargs = dict(scorer_kwargs or {}, layers=layers)

    model.clear_masks()
    m0, base_correct = cal_metrics(model, stop_loader, device)
    trajectory: Trajectory = [{"k": 0, **m0}]
    history: List[List[int]] = [[]]          # history[i] = pruned set at trajectory[i]
    pruned: List[int] = []

    stop_idx: Optional[int] = None
    for k in budget_steps(step_size, max_budget, n_units):
        scores = scorer_fn(model, score_loader, device, **scorer_kwargs).detach().cpu().clone()
        if pruned:
            scores[pruned] = float("-inf")    # never re-pick a pruned neuron
        picks = ranking_from_scores(scores)[: k - len(pruned)]
        pruned = pruned + picks
        history.append(list(pruned))

        apply_pruned(model, pruned, layers)
        mk, _ = cal_metrics(model, stop_loader, device, base_correct=base_correct)
        trajectory.append({"k": len(pruned), **mk})
        stop_idx = check_stopping_rule(trajectory, rule, tol=tol, patience=patience)
        if stop_idx is not None:
            break
    fired = stop_idx is not None
    if stop_idx is None:
        stop_idx = index_if_never_fired(trajectory, rule, tol)

    final = history[stop_idx]
    apply_pruned(model, final, layers)
    return _result(model, method_name, rule, tol, patience, step_size, max_budget,
                   len(final), fired, trajectory, list(final), layers)


def _result(model, method_name, rule, tol, patience, step_size, max_budget,
            stopped_k, fired, trajectory, pruned, layers=("hidden",)) -> MethodResult:
    name = rule_name(rule)
    return make_result(
        model, stopped_k,
        method_name=f"{method_name}+{name}",
        kind="track1_pruning",
        uses_group_labels=False,
        modifies_backbone=True,
        notes=f"Label-free stopping rule '{name}' evaluated on the held-out stop half of cal",
        extra={
            "rule": name,
            "tol": resolve_tol(rule, tol),
            "patience": patience,
            "step_size": step_size,
            "max_budget": max_budget,
            "stopped_k": stopped_k,
            "rule_fired": fired,
            "trajectory": trajectory,
            "pruned_indices": pruned,
            "layers": list(layers),
            **describe(model, pruned, layers),
        },
    )
