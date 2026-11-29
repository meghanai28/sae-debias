"""Track 2: erase directions from the hidden representation, folded into the classifier.

An edit maps the CNN's hidden activations h -> A h + c. In ShortcutCNN the only
thing that reads h is the classifier, so the edit is folded into its weights:
    W <- W A,   b <- b + W c
No SAE, hook, or extra compute is needed at test time.

Edits provided here:
  - orthogonal projection removing span(D[:rank])   (label-free, any direction finder)
      plain:    A = I - QQ^T, c = 0             (removed component -> 0)
      centered: A = I - QQ^T, c = QQ^T mu        (removed component -> its calibration mean)
(The LEACE concept-erasure oracle lives in sae_debias.baselines.track2.leace.)

Optional `recalibrate`: after the edit, refit only the classifier bias by
cross-entropy on the fit (score) half. Uses class labels only, never group
labels. Motivation: removing a shortcut direction can shift the decision
threshold of a head that was trained with the shortcut present.

Rank selection: `project_with_stopping` walks rank 0, 1, ..., R and applies a
label-free stopping rule from `sae_debias.core.stopping` on the stop half.
"""

from __future__ import annotations

from typing import Optional, Tuple, Union

import torch
import torch.nn.functional as F
from torch import nn

from sae_debias.core.interfaces import MethodResult, make_result
from sae_debias.core.stopping import (
    Rule,
    Trajectory,
    cal_metrics,
    check_stopping_rule,
    index_if_never_fired,
    require_fixed_order,
    resolve_tol,
    rule_name,
)


# --------------------------------------------------------------------------
# Linear algebra
# --------------------------------------------------------------------------

@torch.no_grad()
def collect_hidden(model: nn.Module, loader, device="cpu") -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Hidden activations, class labels and group ids (groups returned for oracle use only)."""
    model.eval()
    acts, ys, gs = [], [], []
    for x, y, g in loader:
        acts.append(model.forward_hidden(x.to(device)).cpu())
        ys.append(y.cpu())
        gs.append(g.cpu() if torch.is_tensor(g) else torch.as_tensor(g))
    return torch.cat(acts), torch.cat(ys), torch.cat(gs)


def orthonormal_basis(D: torch.Tensor) -> torch.Tensor:
    """[r, H] directions -> [H, r] orthonormal basis Q whose first j columns span D[:j] (QR)."""
    r, H = D.shape
    if r == 0:
        return torch.zeros(H, 0, dtype=torch.float32)
    Q, _ = torch.linalg.qr(D.T.to(torch.float64))
    return Q.to(torch.float32)


def projection_edit(Q: torch.Tensor, mu: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
    """Affine edit (A, c) removing span(Q). Centered if `mu` is given."""
    H = Q.shape[0]
    P = Q @ Q.T
    A = torch.eye(H, dtype=Q.dtype, device=Q.device) - P
    c = P @ mu.to(Q) if mu is not None else torch.zeros(H, dtype=Q.dtype, device=Q.device)
    return A, c


@torch.no_grad()
def fold_affine_edit(model: nn.Module, A: torch.Tensor, c: torch.Tensor) -> None:
    """Make the classifier read A h + c instead of h:  W <- W A,  b <- b + W c."""
    W = model.classifier.weight
    A, c = A.to(W), c.to(W)
    model.classifier.bias += W @ c
    model.classifier.weight.copy_(W @ A)


def refit_bias(model: nn.Module, acts: torch.Tensor, y: torch.Tensor, steps: int = 100) -> None:
    """Refit ONLY the classifier bias by cross-entropy on (acts, y); weights stay fixed. Class labels only."""
    W = model.classifier.weight.detach().cpu()
    base = acts.to(W) @ W.T
    b = model.classifier.bias.detach().cpu().clone().requires_grad_(True)
    opt = torch.optim.LBFGS([b], lr=1.0, max_iter=steps, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(base + b, y)
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        model.classifier.bias.copy_(b.detach().to(model.classifier.bias))


# --------------------------------------------------------------------------
# Rank editor + stopping
# --------------------------------------------------------------------------

class RankEditor:
    """Applies "remove span(D[:r])" to `model` for any rank r, always starting from the
    original classifier weights (edits never stack)."""

    def __init__(self, model: nn.Module, D: torch.Tensor, fit_loader, *, center: bool = False,
                 recalibrate: bool = False, device: Union[str, torch.device] = "cpu"):
        self.model = model.to(device)
        self.Q = orthonormal_basis(D.detach().cpu())
        self.center, self.recalibrate = center, recalibrate
        self.W0 = model.classifier.weight.detach().clone()
        self.b0 = model.classifier.bias.detach().clone()
        need_fit = center or recalibrate
        if need_fit and fit_loader is None:
            raise ValueError("center/recalibrate need a fit_loader (the score half of cal)")
        self.fit_acts, self.fit_y, _ = collect_hidden(model, fit_loader, device) if need_fit else (None, None, None)
        self.mu = self.fit_acts.mean(0) if center else None

    @property
    def max_rank(self) -> int:
        return self.Q.shape[1]

    @torch.no_grad()
    def reset(self) -> None:
        self.model.classifier.weight.copy_(self.W0)
        self.model.classifier.bias.copy_(self.b0)

    def set_rank(self, r: int) -> None:
        if not 0 <= r <= self.max_rank:
            raise ValueError(f"rank {r} outside [0, {self.max_rank}]")
        self.reset()
        if r == 0:
            return
        A, c = projection_edit(self.Q[:, :r], self.mu)
        fold_affine_edit(self.model, A, c)
        if self.recalibrate:
            refit_bias(self.model, self.fit_acts, self.fit_y)


def project_with_stopping(
    model: nn.Module,
    D: torch.Tensor,
    fit_loader,
    stop_loader,
    rule: Rule = "balanced_acc_plateau",
    *,
    max_rank: Optional[int] = None,
    center: bool = False,
    recalibrate: bool = False,
    tol: Optional[float] = None,
    patience: int = 2,
    device: Union[str, torch.device] = "cpu",
    method_name: str = "projection",
) -> MethodResult:
    """Walk rank 0..R removing span(D[:r]); stop with `rule` on `stop_loader`.

    `fit_loader` (score half) is only used for centering / bias refit; `stop_loader`
    is only used to judge the rule. Rank 0 is the unedited model.
    """
    require_fixed_order(stop_loader)
    editor = RankEditor(model, D, fit_loader, center=center, recalibrate=recalibrate, device=device)
    R = editor.max_rank if max_rank is None else min(int(max_rank), editor.max_rank)

    editor.set_rank(0)
    m0, base_correct = cal_metrics(editor.model, stop_loader, device)
    trajectory: Trajectory = [{"k": 0, **m0}]
    stop_idx: Optional[int] = None
    for r in range(1, R + 1):
        editor.set_rank(r)
        mr, _ = cal_metrics(editor.model, stop_loader, device, base_correct=base_correct)
        trajectory.append({"k": r, **mr})
        stop_idx = check_stopping_rule(trajectory, rule, tol=tol, patience=patience)
        if stop_idx is not None:
            break
    fired = stop_idx is not None
    if stop_idx is None:
        stop_idx = index_if_never_fired(trajectory, rule, tol)

    rank = int(trajectory[stop_idx]["k"])
    editor.set_rank(rank)
    name = rule_name(rule)
    return make_result(
        editor.model, rank,
        method_name=f"{method_name}+{name}",
        kind="track2_projection",
        uses_group_labels=False,
        modifies_backbone=False,   # edit acts on the hidden layer but is folded into classifier weights
        refits_head=recalibrate,
        notes=(f"Remove span of top-{rank} directions from hidden activations, folded into the classifier "
               f"({'centered' if center else 'plain'}{', bias refit' if recalibrate else ''}); "
               f"rank chosen by label-free rule '{name}' on the stop half"),
        extra={
            "rule": name,
            "tol": resolve_tol(rule, tol),
            "patience": patience,
            "max_rank": R,
            "rank": rank,
            "center": center,
            "recalibrate": recalibrate,
            "rule_fired": fired,
            "trajectory": trajectory,
        },
    )
