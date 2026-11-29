"""AFR: Automatic Feature Reweighting (Qiu et al., ICML 2023). Track 2 baseline.

Matches the official code (github.com/AndPotap/afr, train_embeddings.py):
  - weights: exp(-gamma * p_true) from the ERM last layer, class-rebalanced
    (w_i *= N / n_{y_i}, `rebalance_weights`, default on), normalized to sum 1;
    computed once and held fixed
  - loss: sum_i w_i CE_i + lambda * (||W - W_erm||^2 + ||b - b_erm||^2)
  - last layer initialized at the ERM last layer
  - full-batch gradient descent: SGD, no momentum, no weight decay, constant lr,
    gradient-norm clipping at 1.0; one step per epoch
  - early stopping + (gamma, lambda) selection by validation worst-group accuracy
    (uses group labels on the validation set only)
Grids: union of the paper's image-dataset grids (App. B.3):
  gamma in linspace(1, 3, 10) [CelebA] + linspace(4, 20, 33) [Waterbirds];
  lambda in {0, 0.001, 0.01, 0.1, 0.2, 0.3, 0.4}.  500 epochs, lr 1e-2 [Waterbirds].

Data mapping (split discipline): reweighting set = score half of cal (held out from
ERM training, training distribution); validation = stop half.

`selection="val_wga"` is the official protocol (group labels for model selection).
`selection="label_free"` is our variant: same training, but (gamma, lambda, epoch)
chosen by balanced accuracy over the ERM model's right/wrong stop-half examples.
"""

from __future__ import annotations

from typing import Dict, Sequence, Union

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from sae_debias.baselines._head import (
    balanced_acc,
    collect_features,
    install_head,
    softmax_true_prob,
    worst_group_acc,
)
from sae_debias.core.interfaces import MethodResult, make_result

GAMMAS = tuple(float(g) for g in np.concatenate([np.linspace(1, 3, 10), np.linspace(4, 20, 33)]))
LAMBDAS = (0.0, 0.001, 0.01, 0.1, 0.2, 0.3, 0.4)
EPOCHS, LR, GRAD_NORM = 500, 1e-2, 1.0


def afr_weights(logits: torch.Tensor, y: torch.Tensor, gamma: float, rebalance: bool = True) -> torch.Tensor:
    """Official get_exp_weights -> rebalance_weights -> normalize_weights."""
    w = torch.exp(-gamma * softmax_true_prob(logits.double(), y))
    if rebalance:
        for c in torch.unique(y):
            w[y == c] *= len(y) / (y == c).sum()
    return (w / w.sum()).float()


@torch.no_grad()
def _eval_all(W, b, H, y, g, base_correct):
    preds = (torch.einsum("nh,kch->knc", H, W) + b[:, None, :]).argmax(-1)       # [K, N]
    correct = preds == y[None, :]
    wga = torch.stack([correct[:, g == k].float().mean(1) for k in g.unique()]).min(0).values
    parts = [correct[:, m].float().mean(1) for m in (base_correct, ~base_correct) if m.any()]
    bal = torch.stack(parts).mean(0)
    return wga, bal


def afr_sweep(model: nn.Module, fit_loader, stop_loader, *, gammas: Sequence[float] = GAMMAS,
              lambdas: Sequence[float] = LAMBDAS, epochs: int = EPOCHS, lr: float = LR,
              grad_norm: float = GRAD_NORM, device: Union[str, torch.device] = "cpu") -> Dict:
    """Train every (gamma, lambda) head in parallel (heads are independent); track the best
    epoch per head under both selection criteria. Returns the sweep; use `install_afr`."""
    H, y, _, logits = collect_features(model, fit_loader, device)
    Hs, ys, gs, logits_s = collect_features(model, stop_loader, device)
    W0 = model.classifier.weight.detach().cpu().float()
    b0 = model.classifier.bias.detach().cpu().float()
    base_correct = logits_s.argmax(-1) == ys

    configs = [(gm, lm) for gm in gammas for lm in lambdas]
    K = len(configs)
    weights = torch.stack([afr_weights(logits, y, gm) for gm, _ in configs])                # [K, N]
    lam = torch.tensor([lm for _, lm in configs])
    W = W0.unsqueeze(0).repeat(K, 1, 1).requires_grad_(True)                                 # [K, C, H]
    b = b0.unsqueeze(0).repeat(K, 1).requires_grad_(True)                                    # [K, C]

    best = {crit: {"score": torch.full((K,), -1.0), "epoch": torch.zeros(K, dtype=torch.long),
                   "W": W.detach().clone(), "b": b.detach().clone()} for crit in ("val_wga", "label_free")}
    for epoch in range(1, epochs + 1):
        logit_k = torch.einsum("nh,kch->knc", H, W) + b[:, None, :]
        ce = F.cross_entropy(logit_k.reshape(-1, logit_k.shape[-1]), y.repeat(K), reduction="none").view(K, -1)
        reg = ((W - W0) ** 2).sum((1, 2)) + ((b - b0) ** 2).sum(1)
        loss_k = (weights * ce).sum(1) + lam * reg
        gW, gb = torch.autograd.grad(loss_k.sum(), (W, b))
        with torch.no_grad():
            norm = torch.sqrt((gW ** 2).sum((1, 2)) + (gb ** 2).sum(1))
            scale = torch.clamp(grad_norm / (norm + 1e-6), max=1.0)      # torch clip_grad_norm_ per head
            W -= lr * scale[:, None, None] * gW
            b -= lr * scale[:, None] * gb
        wga, bal = _eval_all(W.detach(), b.detach(), Hs, ys, gs, base_correct)
        for crit, score in (("val_wga", wga), ("label_free", bal)):
            better = score > best[crit]["score"]
            best[crit]["score"] = torch.where(better, score, best[crit]["score"])
            best[crit]["epoch"] = torch.where(better, torch.tensor(epoch), best[crit]["epoch"])
            best[crit]["W"][better] = W.detach()[better]
            best[crit]["b"][better] = b.detach()[better]

    return {"configs": configs, "best": best, "epochs": epochs, "lr": lr}


def install_afr(model: nn.Module, sweep: Dict, selection: str = "val_wga") -> MethodResult:
    """Install the selected head. selection: "val_wga" (official) or "label_free" (our variant)."""
    best = sweep["best"][selection]
    k = int(torch.argmax(best["score"]))          # first maximum, like a running best
    gamma, lam = sweep["configs"][k]
    install_head(model, best["W"][k], best["b"][k])
    official = selection == "val_wga"
    table = [{"gamma": gm, "lambda": lm, "best_epoch": int(best["epoch"][i]), "stop_score": float(best["score"][i])}
             for i, (gm, lm) in enumerate(sweep["configs"])]
    selected = {"gamma": gamma, "lambda": lam, "epoch": int(best["epoch"][k]), "stop_score": float(best["score"][k])}
    return make_result(
        model, 0,
        method_name="afr" if official else "afr_label_free",
        kind="head_retrain_or_tune",
        uses_group_labels=official,          # official AFR uses group labels for model selection only
        modifies_backbone=False,
        refits_head=True,
        notes=(f"AFR (official training): gamma={gamma:.3g}, lambda={lam}, epoch {selected['epoch']}; selected by "
               + ("stop-half worst-group accuracy (group labels, official protocol)" if official
                  else "label-free balanced accuracy on the stop half (our variant)")),
        extra={"selection": selection, "selected": selected, "configs": table,
               "epochs": sweep["epochs"], "lr": sweep["lr"]},
    )
