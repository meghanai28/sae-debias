"""Shared helpers for baselines that work on the frozen CNN features (last-layer methods)."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


@torch.no_grad()
def collect_features(model: nn.Module, loader, device="cpu") -> Tuple[torch.Tensor, ...]:
    """Frozen hidden features h, labels y, group ids g, and the model's logits (all on CPU)."""
    model.eval()
    H, Y, G, L = [], [], [], []
    for x, y, g in loader:
        h = model.forward_hidden(x.to(device))
        L.append(model.classifier(h).cpu())
        H.append(h.cpu()); Y.append(y.cpu()); G.append(torch.as_tensor(g).cpu())
    return torch.cat(H), torch.cat(Y).long(), torch.cat(G).long(), torch.cat(L)


def balanced_group_indices(groups: np.ndarray, rng: np.random.RandomState) -> np.ndarray:
    """Official DFR subsampling: shuffle each group's indices, keep the first min-group-size of each."""
    groups = np.asarray(groups)
    g_idx = [np.where(groups == g)[0] for g in np.unique(groups)]
    for g in g_idx:
        rng.shuffle(g)
    min_g = min(len(g) for g in g_idx)
    return np.concatenate([g[:min_g] for g in g_idx])


@torch.no_grad()
def install_head(model: nn.Module, W: torch.Tensor, b: torch.Tensor,
                 mu: Optional[torch.Tensor] = None, sigma: Optional[torch.Tensor] = None) -> None:
    """Set model.classifier to (W, b). If they were fit on (h - mu) / sigma, fold that in."""
    W, b = W.detach().to(torch.float32), b.detach().to(torch.float32)
    if mu is not None:
        mu, sigma = mu.to(torch.float32), sigma.to(torch.float32)
        W = W / sigma
        b = b - W @ mu
    model.classifier.weight.copy_(W.to(model.classifier.weight))
    model.classifier.bias.copy_(b.to(model.classifier.bias))


def worst_group_acc(correct: torch.Tensor, groups: torch.Tensor) -> float:
    return min(correct[groups == k].float().mean().item() for k in groups.unique())


def balanced_acc(correct: torch.Tensor, base_correct: torch.Tensor) -> float:
    """Mean of accuracy on the base model's right examples and on its wrong ones (label-free)."""
    parts = [correct[m].float().mean().item() for m in (base_correct, ~base_correct) if m.any()]
    return sum(parts) / len(parts)


def softmax_true_prob(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return F.softmax(logits, dim=-1).gather(1, y.unsqueeze(1)).squeeze(1)
