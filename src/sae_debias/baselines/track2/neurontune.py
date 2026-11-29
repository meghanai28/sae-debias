"""NeuronTune (Zheng, Ye, Zhang, ICML 2025). Track 2 baseline; label-free (no group labels).

Matches the official code (github.com/gtzheng/NeuronTune, algorithms/neuron_tune.py) in
the configuration of its README (the NeuronTune-dagger variant: split_val=0.5,
train_split = identify_split = val_subset1, class_balanced=True, SGD lr 1e-3,
momentum 0.9, weight_decay 1e-4, batch 128, num_batches 200, epoch 10, threshold 0,
process_embeddings False):

  identify (cal_spurious_scores / identify_spu_dims), on the identification split:
      for each class c, with correctness from the CURRENT masked last layer:
        delta_i^c = median(|v_i| on misclassified c) - median(|v_i| on correct c)
        (no misclassified -> delta = 0; no correct -> correct median = 0)
      biased dims = union over classes of {i : delta_i^c > threshold}
  suppress: a weight mask on the last layer (W * mask, mask[:, biased] = 0); the masked
      layer is used at train AND test time
  tune: last layer initialized from ERM; loop for 2 * epoch passes; each pass applies the
      mask from the latest identification, then trains on `num_batches` class-balanced
      batches (batch_size // n_classes per class, with replacement); after every even
      pass: re-identify with the current head (replaces, not accumulates, the set) and
      compute SFit = sum over classes and ALL dims of |delta_i^c|
  select: the checkpoint with the highest SFit (label-free; the paper's model selection)

Data mapping (split discipline): identification = tuning = score half of cal (val_subset1);
the stop half (val_subset2) is used only to log reference metrics, never to select.
"""

from __future__ import annotations

from typing import Union

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from sae_debias.baselines._head import collect_features, install_head, worst_group_acc
from sae_debias.core.interfaces import MethodResult, make_result

EPOCH, NUM_BATCHES, BATCH_SIZE = 10, 200, 128
LR, MOMENTUM, WEIGHT_DECAY, THRESHOLD = 1e-3, 0.9, 1e-4, 0.0


def spuriousness_scores(H: torch.Tensor, y: torch.Tensor, pred: torch.Tensor, n_classes: int) -> np.ndarray:
    """Official cal_spurious_scores: [n_classes, M] median(|v| mis) - median(|v| cor), per class."""
    H, y, pred = H.numpy(), y.numpy(), pred.numpy()
    scores = []
    for c in range(n_classes):
        cls = np.abs(H[y == c])
        res = pred[y == c]
        cor, mis = cls[res == c], cls[res != c]
        cor_med = np.median(cor, axis=0) if len(cor) > 0 else np.zeros(H.shape[1])
        mis_med = np.median(mis, axis=0) if len(mis) > 0 else cor_med
        scores.append(mis_med - cor_med)
    return np.stack(scores)


def biased_dims(scores: np.ndarray, threshold: float = THRESHOLD) -> np.ndarray:
    """Union over classes of dims with score > threshold (official identify_spu_dims)."""
    return np.unique(np.concatenate([np.where(s > threshold)[0] for s in scores]))


def neurontune(model: nn.Module, fit_loader, stop_loader, *, n_classes: int, epoch: int = EPOCH,
               num_batches: int = NUM_BATCHES, batch_size: int = BATCH_SIZE, lr: float = LR,
               momentum: float = MOMENTUM, weight_decay: float = WEIGHT_DECAY, threshold: float = THRESHOLD,
               seed: int = 0, device: Union[str, torch.device] = "cpu") -> MethodResult:
    model = model.to(device)
    H, y, _, _ = collect_features(model, fit_loader, device)       # identification = tuning split
    Hs, ys, gs, _ = collect_features(model, stop_loader, device)   # reference logging only
    W = nn.Parameter(model.classifier.weight.detach().cpu().clone())
    b = nn.Parameter(model.classifier.bias.detach().cpu().clone())
    mask = torch.ones_like(W)
    logits = lambda X: X @ (W * mask).T + b                        # official MaskLayer.forward

    def identify():
        with torch.no_grad():
            s = spuriousness_scores(H, y, logits(H).argmax(-1), n_classes)
        return biased_dims(s, threshold), s

    dims, _ = identify()                                           # initial: ERM head, no mask
    opt = torch.optim.SGD([W, b], lr=lr, momentum=momentum, weight_decay=weight_decay)
    rng = np.random.RandomState(seed)
    classes = np.unique(y.numpy())
    cls_idx = {c: np.where(y.numpy() == c)[0] for c in classes}
    per_class = max(batch_size // len(classes), 1)                 # official ClassBalancedSampler

    best, checkpoints = None, []
    for it in range(epoch * 2):
        mask = torch.ones_like(W)
        mask[:, dims] = 0.0
        for _ in range(num_batches):
            idx = np.concatenate([rng.choice(cls_idx[c], per_class, replace=True) for c in classes])
            opt.zero_grad()
            F.cross_entropy(logits(H[idx]), y[idx]).backward()
            opt.step()
        if it % 2 == 0:
            with torch.no_grad():
                correct_s = logits(Hs).argmax(-1) == ys
            ckpt = {"pass": it, "epoch": it // 2, "n_masked": int(len(dims)),
                    "masked_dims": [int(i) for i in dims],
                    "W": (W * mask).detach().clone(), "b": b.detach().clone(),
                    "stop_acc": correct_s.float().mean().item(),
                    "stop_wga_reference": worst_group_acc(correct_s, gs)}
            dims, s = identify()                                   # re-identify with the current head
            ckpt["sfit"] = float(np.abs(s).sum())
            checkpoints.append(ckpt)
            if best is None or ckpt["sfit"] > best["sfit"]:
                best = ckpt

    install_head(model, best["W"], best["b"])
    table = [{k: v for k, v in c.items() if k not in ("W", "b")} for c in checkpoints]
    selected = {k: v for k, v in best.items() if k not in ("W", "b")}
    return make_result(
        model, int(best["n_masked"]),
        method_name="neurontune",
        kind="head_retrain_or_tune",
        uses_group_labels=False,
        modifies_backbone=False,
        refits_head=True,
        notes=(f"NeuronTune (official procedure): {best['n_masked']} biased dims masked in the last layer, "
               f"checkpoint epoch {best['epoch']} selected by max SFit (label-free)"),
        extra={"selection": "sfit", "selected": selected, "checkpoints": table},
    )
