"""Label-free group inference: split each class into bias-ALIGNED vs bias-CONFLICTING examples.

Most methods that remove spurious correlations (GroupDRO, JTT, DFR, AFR) first separate the
examples that follow the shortcut from the ones that break it, then train on a balanced mix.
This module builds that split WITHOUT group labels, so any track or phase can reuse it.

Sources of pseudo-groups:

  source="sae_knn" (our method, default)
      Conflicting examples are OUTLIERS within their class in SAE code space: a red 7 has a
      different code from the other 7s. Score = 1 - mean cosine similarity of an example's SAE
      code to its `knn` nearest same-class neighbours in the score half (itself excluded).
      Cutoff per class = median + `mad_k` * 1.4826 * MAD of the score-half scores (a robust
      outlier rule; no group labels and no assumed conflict rate). On Colored MNIST (seed 0,
      stop half) this scores AUROC 0.976 for finding conflicting images vs 0.962 on the raw
      hidden layer, and mad_k=8 flags 154 images with precision 0.55 / recall 0.80.

  source="sae" (attribution voting; superseded, kept as an ablation)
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
SOURCES = ("sae_knn", "sae", "erm_errors", "oracle")


@dataclass
class GroupInferer:
    """Fitted pseudo-group rule. Build with `fit_group_inferer`, apply with `.assign(...)`."""

    source: str
    n_classes: int
    harmful_latents: List[int] = field(default_factory=list)   # SAE feature ids, most harmful first
    owners: List[int] = field(default_factory=list)            # owner class of each harmful feature
    true_conflict: Optional[Callable[[torch.Tensor], torch.Tensor]] = None   # oracle source only
    knn: int = 10                                              # sae_knn: neighbours
    mad_k: float = 8.0                                         # sae_knn: cutoff = median + mad_k * MAD
    fit_codes: Optional[torch.Tensor] = None                   # sae_knn: unit-norm score-half codes
    fit_labels: Optional[torch.Tensor] = None
    fit_H: Optional[torch.Tensor] = None                       # to recognise the fit split (self excluded)
    thresholds: List[float] = field(default_factory=list)      # sae_knn: per-class cutoff

    def _codes(self, sae: nn.Module, H: torch.Tensor) -> torch.Tensor:
        """Activations of the harmful features, [n, len(harmful_latents)]."""
        dev = next(sae.parameters()).device
        idx = torch.tensor(self.harmful_latents, dtype=torch.long)
        with torch.no_grad():
            return torch.cat([sae.encode(c.to(dev)).cpu()[:, idx] for c in torch.split(H, 2048)])

    def codes(self, sae: nn.Module, H: torch.Tensor) -> torch.Tensor:
        """Unit-norm full SAE codes."""
        dev = next(sae.parameters()).device
        with torch.no_grad():
            z = torch.cat([sae.encode(c.to(dev)).cpu() for c in torch.split(H, 2048)])
        return torch.nn.functional.normalize(z, dim=1)

    def outlier_scores(self, sae: nn.Module, H: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """1 - mean cosine to the knn nearest same-class score-half codes (self excluded on the fit split)."""
        is_fit = self.fit_H is not None and H.shape == self.fit_H.shape and torch.equal(H, self.fit_H)
        Z = self.codes(sae, H)
        out = torch.zeros(len(H))
        for c in range(self.n_classes):
            rows, ref = y == c, self.fit_codes[self.fit_labels == c]
            if not rows.any() or len(ref) == 0:
                continue
            k = min(self.knn + int(is_fit), len(ref))
            sims = (Z[rows] @ ref.T).topk(k, dim=1).values
            if is_fit:
                sims = sims[:, 1:]
            out[rows] = 1 - sims.mean(1)
        return out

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
        if self.source == "sae_knn":
            thr = torch.tensor(self.thresholds)[y]
            return self.outlier_scores(sae, H, y) > thr
        vote = self.votes(sae, H)
        return (vote != NONE) & (vote != y)


def pseudo_group_ids(y: torch.Tensor, conflicting: torch.Tensor) -> torch.Tensor:
    return 2 * y.long() + conflicting.long()


def fit_group_inferer(model: nn.Module, fit_loader, *, n_classes: int, source: str = "sae_knn",
                      sae: Optional[nn.Module] = None, max_latents: int = 32,
                      knn: int = 10, mad_k: float = 8.0,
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
        raise ValueError(f"source={source!r} needs an SAE")

    if source == "sae_knn":
        inferer.knn, inferer.mad_k = knn, mad_k
        H, y, _, _ = collect_features(model, fit_loader, device)
        inferer.fit_H, inferer.fit_labels = H, y
        inferer.fit_codes = inferer.codes(sae, H)
        s = inferer.outlier_scores(sae, H, y)
        for c in range(n_classes):
            v = s[y == c]
            if len(v) == 0:
                inferer.thresholds.append(float("inf"))
                continue
            med = v.median()
            inferer.thresholds.append(float(med + mad_k * 1.4826 * (v - med).abs().median()))
        return inferer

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
