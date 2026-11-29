"""Label-free stopping rules shared by every track.

An edit is applied in growing steps (Track 1: more pruned neurons; Track 2:
higher projection rank). After every step the edited model is measured on a
held-out calibration half, and a rule decides whether to stop. Nothing here
reads group labels: batches are unpacked as `(x, y, *_)` and group ids are
ignored.

Calibration data is split into two disjoint halves (`split_cal_dataset`):
  - score_loader: used ONLY to choose the edit (rank neurons / find directions)
  - stop_loader:  used ONLY to evaluate stopping rules
so the stopping signal is never measured on the same mistakes that chose the
edit.

Rules (each returns the trajectory index to revert to, or None to continue):
  - "fixed":                never stops early; go to the maximum step.
  - "loss_plateau":         stop when mean cal loss has not dropped by more than
                            `tol` for `patience` steps; revert to the best step.
                            (Naive rule from the project plan; expected to stop
                            at step 0 on in-distribution cal data.)
  - "acc_drop":             stop once cal accuracy falls more than `tol` below
                            its step-0 value; revert to the previous step.
  - "balanced_acc_plateau": stop when balanced accuracy over the UNEDITED
                            model's right/wrong slices has not improved by more
                            than `tol` for `patience` steps; revert to the best.
                            Step 0 is 0.5 by construction.

The step loops themselves live with each track:
`sae_debias.track1.stopping` (neuron pruning) and
`sae_debias.track2.projection` (direction projection).
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset, SequentialSampler, Subset

Trajectory = List[Dict[str, float]]
RuleFn = Callable[[Trajectory], Optional[int]]
Rule = Union[str, RuleFn]

RULES = ("fixed", "loss_plateau", "acc_drop", "balanced_acc_plateau")

# Per-rule tolerances: the metrics live on different scales.
DEFAULT_TOL: Dict[str, float] = {
    "fixed": 0.0,
    "loss_plateau": 1e-3,          # mean cross-entropy
    "acc_drop": 0.01,              # 1 accuracy point of collateral damage
    "balanced_acc_plateau": 0.005, # half a balanced-accuracy point
}

# Offset so the split never shares a random stream with data generation
# (colors use `seed`, test uses `seed + 1000`, train/cal split uses `seed + 2000`).
_SPLIT_SEED_OFFSET = 3000


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------

def split_cal_dataset(
    cal_dataset: Dataset,
    seed: int,
    batch_size: int = 256,
) -> Tuple[DataLoader, DataLoader]:
    """Split calibration data into disjoint (score_loader, stop_loader) halves.

    Pass the run seed; each seed gets its own split. Both loaders are built
    here with shuffle=False: `stop_loader` MUST keep a fixed order because the
    unedited model's per-example correctness (`base_correct`) is aligned to
    examples by position.
    """
    n = len(cal_dataset)
    gen = torch.Generator().manual_seed(seed + _SPLIT_SEED_OFFSET)
    perm = torch.randperm(n, generator=gen).tolist()
    mid = n // 2
    score_loader = DataLoader(Subset(cal_dataset, perm[:mid]), batch_size=batch_size, shuffle=False)
    stop_loader = DataLoader(Subset(cal_dataset, perm[mid:]), batch_size=batch_size, shuffle=False)
    return score_loader, stop_loader


def require_fixed_order(loader) -> None:
    """Raise if `loader` shuffles (base_correct is aligned by position)."""
    if isinstance(loader, DataLoader) and not isinstance(loader.sampler, SequentialSampler):
        raise ValueError(
            "stop_loader must not shuffle: base_correct is aligned by position. "
            "Build it with split_cal_dataset() or DataLoader(..., shuffle=False)."
        )


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------

@torch.no_grad()
def cal_metrics(
    model: nn.Module,
    loader,
    device: Union[str, torch.device] = "cpu",
    base_correct: Optional[torch.Tensor] = None,
) -> Tuple[Dict[str, float], torch.Tensor]:
    """Label-free calibration metrics. Returns `(metrics, correct)`.

    `base_correct` is the unedited model's per-example correctness on the same
    loader (same order). When omitted, the current model is treated as the
    base, so balanced accuracy is 0.5 whenever it makes any mistake.
    An empty slice (e.g. no base mistakes) falls back to the other slice's acc.
    """
    model.eval()
    total_loss, total_n = 0.0, 0
    chunks: List[torch.Tensor] = []
    for batch in loader:
        x, y = batch[0].to(device), batch[1].to(device)   # group ids (batch[2]) never read
        logits = model(x)
        total_loss += F.cross_entropy(logits, y, reduction="sum").item()
        total_n += y.numel()
        chunks.append((logits.argmax(-1) == y).cpu())

    correct = torch.cat(chunks)
    ref = correct if base_correct is None else base_correct.to(torch.bool).cpu()
    if ref.shape != correct.shape:
        raise ValueError(f"base_correct has {ref.numel()} entries but loader yielded {correct.numel()}")

    acc = correct.float().mean().item()
    right, wrong = ref, ~ref
    right_acc = correct[right].float().mean().item() if right.any() else None
    wrong_acc = correct[wrong].float().mean().item() if wrong.any() else None
    if right_acc is None and wrong_acc is None:
        balanced = acc
    elif right_acc is None:
        balanced = wrong_acc
    elif wrong_acc is None:
        balanced = right_acc
    else:
        balanced = 0.5 * (right_acc + wrong_acc)

    metrics = {
        "loss": total_loss / max(total_n, 1),
        "acc": acc,
        "right_acc": right_acc,   # None when the slice is empty (JSON null)
        "wrong_acc": wrong_acc,
        "balanced_acc": balanced,
        "n_base_right": int(right.sum()),
        "n_base_wrong": int(wrong.sum()),
    }
    return metrics, correct


# --------------------------------------------------------------------------
# Rules
# --------------------------------------------------------------------------

def rule_name(rule: Rule) -> str:
    return rule if isinstance(rule, str) else getattr(rule, "__name__", "custom")


def resolve_tol(rule: Rule, tol: Optional[float]) -> float:
    if tol is not None:
        return float(tol)
    return DEFAULT_TOL.get(rule, 0.0) if isinstance(rule, str) else 0.0


def _plateau_best(values: Sequence[float], tol: float, higher_is_better: bool) -> int:
    """Index of the last step that beat the running best by more than `tol`."""
    best_idx, best = 0, values[0]
    for i in range(1, len(values)):
        v = values[i]
        if (v > best + tol) if higher_is_better else (v < best - tol):
            best_idx, best = i, v
    return best_idx


def check_stopping_rule(
    trajectory: Trajectory,
    rule: Rule,
    tol: Optional[float] = None,
    patience: int = 2,
) -> Optional[int]:
    """Return the trajectory index to revert to if `rule` fires now, else None."""
    if callable(rule):
        return rule(trajectory)
    if rule not in RULES:
        raise ValueError(f"Unknown stopping rule: {rule!r}. Choose from {RULES} or pass a callable.")
    if patience < 1:
        raise ValueError("patience must be >= 1")
    tol = resolve_tol(rule, tol)
    if rule == "fixed" or len(trajectory) <= 1:
        return None

    last = len(trajectory) - 1
    if rule == "balanced_acc_plateau":
        best = _plateau_best([t["balanced_acc"] for t in trajectory], tol, higher_is_better=True)
        return best if last - best >= patience else None
    if rule == "loss_plateau":
        best = _plateau_best([t["loss"] for t in trajectory], tol, higher_is_better=False)
        return best if last - best >= patience else None
    # acc_drop
    if trajectory[0]["acc"] - trajectory[-1]["acc"] > tol:
        return last - 1
    return None


def index_if_never_fired(trajectory: Trajectory, rule: Rule, tol: Optional[float]) -> int:
    """Where to stop when the steps run out before the rule fires."""
    tol_v = resolve_tol(rule, tol)
    if rule == "balanced_acc_plateau":
        return _plateau_best([t["balanced_acc"] for t in trajectory], tol_v, higher_is_better=True)
    if rule == "loss_plateau":
        return _plateau_best([t["loss"] for t in trajectory], tol_v, higher_is_better=False)
    return len(trajectory) - 1   # fixed, acc_drop, custom: use the last step reached


def budget_steps(step_size: int, max_budget: int, cap: int) -> List[int]:
    """Step grid step_size, 2*step_size, ... up to min(max_budget, cap), always ending at the max."""
    if step_size < 1:
        raise ValueError("step_size must be >= 1")
    max_k = min(int(max_budget), cap)
    ks = list(range(step_size, max_k + 1, step_size))
    if max_k > 0 and (not ks or ks[-1] != max_k):
        ks.append(max_k)
    return ks
