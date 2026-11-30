"""LEACE (Belrose et al., NeurIPS 2023): least-squares concept erasure. Track 2 ORACLE reference.

Uses the official implementation, EleutherAI's `concept-erasure` package
(`LeaceFitter` with its defaults: method="leace", affine=True, constrain_cov_trace=True,
shrinkage=True, svd_tol=0.01). It needs concept labels (here: color), so it is a
concept-labeled oracle, never a label-free method.

The eraser x -> x - L R (x - mu) is folded into the classifier (W <- W A, b <- b + W c
with A = I - L R, c = L R mu), like the Track 2 projections.

Fit data: the score half of cal. With balance_groups=True (default) the eraser is fit
on an official-DFR-style group-balanced subsample: on the raw score half, color agrees
with the label 98% of the time, so erasing color there also erases label information
and over-corrects (color-matching groups collapse on test).
"""

from __future__ import annotations

from typing import Callable, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from concept_erasure import LeaceFitter
from torch import nn

from sae_debias.baselines._head import balanced_group_indices, collect_features
from sae_debias.core.interfaces import MethodResult, make_result
from sae_debias.track2.projection import fold_affine_edit, refit_bias


def leace_edit(acts: torch.Tensor, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Official LEACE eraser as an affine edit (A, c): x -> A x + c. `z` = integer concept labels."""
    return leace_edit_matrix(acts, F.one_hot(z.long()))


def leace_edit_matrix(acts: torch.Tensor, Z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Same eraser for a concept MATRIX Z [n, d] (e.g. several one-hot blocks side by side, one per
    cue type). LEACE removes linear predictability of every column of Z at once."""
    X = acts.to(torch.float64)
    Z = Z.to(torch.float64)
    eraser = LeaceFitter.fit(X, Z).eraser
    LR = eraser.proj_left @ eraser.proj_right
    A = torch.eye(X.shape[1], dtype=torch.float64) - LR
    c = LR @ eraser.bias if eraser.bias is not None else torch.zeros(X.shape[1], dtype=torch.float64)
    return A.to(torch.float32), c.to(torch.float32)


def residualize_by_class(Z: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Z minus its per-class mean (each column centered within each class)."""
    Z = Z.clone()
    for c in y.unique():
        m = y == c
        Z[m] -= Z[m].mean(0)
    return Z


def apply_leace(model: nn.Module, fit_loader, concept_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
                *, concept_matrix: Optional[torch.Tensor] = None, residualize_on_labels: bool = False,
                recalibrate: bool = False, balance_groups: bool = True, seed: int = 0,
                device: Union[str, torch.device] = "cpu", concept_name: str = "concept") -> MethodResult:
    """Give EITHER `concept_fn(group_ids) -> concept labels` (e.g. color = group % 10), OR
    `concept_matrix` [n, d]: one row per example of `fit_loader`, in loader order (Phase 2 uses
    one one-hot block per cue type; examples without that cue get zeros in its block).

    `residualize_on_labels=True` (concept_matrix only): subtract each concept column's mean within
    each CLASS before fitting, so LEACE erases only the concept information that the class label
    does not already explain (class-conditional erasure). This is the alternative to group
    balancing when the concept agrees with the label most of the time: Phase 2's group-balanced
    subsample keeps ~1 image per (digit, cue value) cell (about 60 images), far too few to fit an
    eraser, while residualizing lets the eraser fit on the whole fit set."""
    if (concept_fn is None) == (concept_matrix is None):
        raise ValueError("give exactly one of concept_fn or concept_matrix")
    model = model.to(device)
    acts, y, g, _ = collect_features(model, fit_loader, device)
    if concept_matrix is not None and len(concept_matrix) != len(g):
        raise ValueError(f"concept_matrix has {len(concept_matrix)} rows, fit_loader has {len(g)} examples")
    idx = (torch.as_tensor(balanced_group_indices(g.numpy(), np.random.RandomState(seed)))
           if balance_groups else torch.arange(len(g)))
    if residualize_on_labels and concept_matrix is None:
        raise ValueError("residualize_on_labels needs concept_matrix")
    if concept_matrix is not None:
        Z = concept_matrix[idx].to(torch.float64)
        Z = Z[:, Z.sum(0) > 0]          # drop all-zero columns (concepts absent from the fit subset)
        if residualize_on_labels:
            Z = residualize_by_class(Z, y[idx])
            Z = Z[:, Z.abs().sum(0) > 1e-9]   # columns fully explained by the class carry nothing
        A, c = leace_edit_matrix(acts[idx], Z)
    else:
        A, c = leace_edit(acts[idx], concept_fn(g[idx]))
    fold_affine_edit(model, A, c)
    if recalibrate:
        refit_bias(model, acts, y)   # classifier weights already contain the edit (W A)
    return make_result(
        model, 1,
        method_name=f"leace_{concept_name}",
        kind="concept_oracle",
        uses_group_labels=False,
        uses_concept_labels=True,
        modifies_backbone=False,
        refits_head=recalibrate,
        notes=(f"LEACE (official concept-erasure LeaceFitter) erasing '{concept_name}' "
               f"(concept labels from group ids{', fit on a group-balanced subsample' if balance_groups else ''}); "
               "oracle reference only"),
        extra={"recalibrate": recalibrate, "balance_groups": balance_groups,
               "residualize_on_labels": residualize_on_labels, "n_fit": int(len(idx))},
    )
