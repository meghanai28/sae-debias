"""Label-free group inference: split each class into bias-ALIGNED vs bias-CONFLICTING examples.

Most methods that remove spurious correlations (GroupDRO, JTT, DFR, AFR) first separate the
examples that follow the shortcut from the ones that break it, then train on a balanced mix.
This module builds that split WITHOUT group labels, so any track or phase can reuse it.

Two sources of pseudo-groups:

  source="sae" (our method)
      1. Rank SAE features by attribution on the ERM model's calibration mistakes
         (models.sae.sae_feature_attribution, the same rule as the Track 2 `sae` finder) and keep
         the top `max_latents` harmful ones (score > 0). On Colored MNIST these are expected to be
         color features.
      2. Each harmful feature gets an OWNER class: the class whose examples activate it most on
         average (class labels only). On Colored MNIST the "red" features are owned by the digit
         whose color is red, even when the SAE splits one color over several features.
      3. Each example's harmful features vote for their owners, weighted by activation. The
         example is CONFLICTING when the vote goes to a class other than its own label (its
         shortcut points at the wrong class), and ALIGNED otherwise, including when no harmful
         feature fires.
      Owners are fit once (on the score half) and reused on any other split, so score-half and
      stop-half pseudo-groups mean the same thing.

  source="erm_errors" (ablation, JTT-style)
      CONFLICTING = misclassified by the ERM model. No SAE. Tells us whether the SAE adds
      anything over the cheapest possible grouping.

  source="oracle" (reference)
      CONFLICTING = the TRUE aligned/conflicting split (reads group labels). Same 2-per-class
      granularity as the methods above, so comparing against it separates "how good is the
      grouping?" from "how good is retraining once the grouping is right?".

Pseudo-group id = 2 * class + conflicting  (2 * n_classes groups; 20 on Colored MNIST).
We deliberately do NOT try to recover the full (digit, color) cells: with ~2% conflicting data,
most of those 100 cells hold 0-2 calibration images, and balancing to the smallest group would
leave almost nothing to train on.

True group labels are read ONLY by `grouping_quality`, which logs how well the pseudo-groups
match the real aligned/conflicting split. Nothing chooses or fits anything with them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import torch
from torch import nn

from sae_debias.baselines._head import collect_features
from sae_debias.models.sae import sae_feature_attribution

NONE = -1                       # vote when no harmful feature fires
SOURCES = ("sae", "erm_errors", "oracle")


@dataclass
class GroupInferer:
    """Fitted pseudo-group rule. Build with `fit_group_inferer`, apply with `.assign(...)`."""

    source: str
    n_classes: int
    harmful_latents: List[int] = field(default_factory=list)   # SAE feature ids, most harmful first
    owners: List[int] = field(default_factory=list)            # owner class of each harmful feature
    true_conflict: Optional[Callable[[torch.Tensor], torch.Tensor]] = None   # oracle source only

    def _codes(self, sae: nn.Module, H: torch.Tensor) -> torch.Tensor:
        """Activations of the harmful features, [n, len(harmful_latents)]."""
        dev = next(sae.parameters()).device
        idx = torch.tensor(self.harmful_latents, dtype=torch.long)
        with torch.no_grad():
            return torch.cat([sae.encode(c.to(dev)).cpu()[:, idx] for c in torch.split(H, 2048)])

    def votes(self, sae: nn.Module, H: torch.Tensor) -> torch.Tensor:
        """Class the harmful features vote for (activation-weighted), or NONE if none fires."""
        if not self.harmful_latents:
            return torch.full((H.shape[0],), NONE, dtype=torch.long)
        z = self._codes(sae, H)
        tally = torch.zeros(H.shape[0], self.n_classes)
        tally.index_add_(1, torch.tensor(self.owners, dtype=torch.long), z)
        top_val, vote = tally.max(dim=1)
        vote[top_val <= 0] = NONE
        return vote

    def assign(self, H: torch.Tensor, y: torch.Tensor, logits: torch.Tensor,
               sae: Optional[nn.Module] = None, g_true: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Boolean `conflicting` per row (features H, labels y, ERM logits)."""
        if self.source == "erm_errors":
            return logits.argmax(-1) != y
        if self.source == "oracle":
            return self.true_conflict(g_true).bool()
        vote = self.votes(sae, H)
        return (vote != NONE) & (vote != y)


def pseudo_group_ids(y: torch.Tensor, conflicting: torch.Tensor) -> torch.Tensor:
    return 2 * y.long() + conflicting.long()


def fit_group_inferer(model: nn.Module, fit_loader, *, n_classes: int, source: str = "sae",
                      sae: Optional[nn.Module] = None, max_latents: int = 32,
                      true_conflict: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
                      device="cpu") -> GroupInferer:
    """Fit the pseudo-group rule on `fit_loader` (the score half). Reads class labels only
    (except source="oracle", which is a reference and reads group labels through `true_conflict`)."""
    if source not in SOURCES:
        raise ValueError(f"source must be one of {SOURCES}, got {source!r}")
    inferer = GroupInferer(source=source, n_classes=n_classes)
    if source == "erm_errors":
        return inferer
    if source == "oracle":
        if true_conflict is None:
            raise ValueError("source='oracle' needs true_conflict")
        inferer.true_conflict = true_conflict
        return inferer
    if sae is None:
        raise ValueError("source='sae' needs an SAE")

    score = sae_feature_attribution(model, sae, fit_loader, device)
    order = torch.argsort(score, descending=True, stable=True)
    inferer.harmful_latents = [int(f) for f in order[:max_latents] if score[f] > 0]
    if not inferer.harmful_latents:
        return inferer

    H, y, _, _ = collect_features(model, fit_loader, device)
    z = inferer._codes(sae, H)
    class_mean = torch.stack([z[y == c].mean(0) if (y == c).any() else torch.zeros(z.shape[1])
                              for c in range(n_classes)])           # [n_classes, n_harmful]
    inferer.owners = [int(c) for c in class_mean.argmax(0)]
    return inferer


def infer_groups(model: nn.Module, inferer: GroupInferer, loader, *, sae: Optional[nn.Module] = None,
                 device="cpu"):
    """Features, labels, TRUE groups (diagnostics only), pseudo-group ids and the conflicting mask."""
    H, y, g_true, logits = collect_features(model, loader, device)
    conflicting = inferer.assign(H, y, logits, sae, g_true)
    return H, y, g_true, pseudo_group_ids(y, conflicting), conflicting


def true_conflict_from_groups(n_attr: int) -> Callable[[torch.Tensor], torch.Tensor]:
    """Registry convention (Colored MNIST, Multi-cue MNIST): group = n_attr * label + attribute,
    conflicting (mismatched) when attribute != label."""
    return lambda g: (g // n_attr) != (g % n_attr)


def grouping_quality(conflicting: torch.Tensor, true_conflicting: torch.Tensor) -> dict:
    """How well the inferred split matches the real one (DIAGNOSTIC ONLY, uses group labels)."""
    p, t = conflicting.bool(), true_conflicting.bool()
    tp = int((p & t).sum())
    n_pred, n_true = int(p.sum()), int(t.sum())
    precision = tp / n_pred if n_pred else 0.0
    recall = tp / n_true if n_true else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"n": int(len(p)), "n_pred_conflicting": n_pred, "n_true_conflicting": n_true,
            "true_positives": tp, "precision": precision, "recall": recall, "f1": f1,
            "accuracy": float((p == t).float().mean()),
            "base_rate": n_true / len(t) if len(t) else 0.0}
