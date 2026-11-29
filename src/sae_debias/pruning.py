"""Track 1 neuron pruning methods.

Group labels are never passed to these functions. Mistake sets are derived
from calibration predictions and are the only supervision used for pruning.
"""

from __future__ import annotations

from typing import Iterable

import torch
from torch import nn

from sae_debias.interfaces import make_result


def _as_keep(model: nn.Module, indices: Iterable[int], budget: int) -> torch.Tensor:
    hidden_dim = model.hidden.out_features
    indices = torch.as_tensor(list(indices), dtype=torch.long)
    indices = indices.unique()
    prune = indices[: min(budget, hidden_dim)]
    keep = torch.ones(hidden_dim, dtype=torch.bool)
    keep[prune] = False
    return torch.nonzero(keep).flatten()


def sae_guided_pruning(model, cal_loader, budget, sae, device="cpu", **kwargs):
    model.eval()
    activations, mistakes, _ = collect_calibration(model, cal_loader, device)
    with torch.no_grad():
        z = sae.encode(activations.to(device))
        mistake_mask = mistakes.to(device)
        if mistake_mask.any() and (~mistake_mask).any():
            diff = z[mistake_mask].mean(0) - z[~mistake_mask].mean(0)
        elif mistake_mask.any():
            diff = z[mistake_mask].mean(0)
        else:
            diff = z[~mistake_mask].mean(0)
        decoder = sae.decoder.weight.detach()  # [hidden neurons, SAE latents]
        neuron_scores = (decoder * diff.unsqueeze(0)).abs().sum(1).cpu()

    keep = _as_keep(model, torch.argsort(neuron_scores, descending=True).tolist(), budget)
    model.set_hidden_mask(keep)
    return make_result(model, int(budget), method_name="topk_sae_guided", kind="track1_pruning",
                       uses_group_labels=False, modifies_backbone=True,
                       notes="Top-k SAE mistake-vs-correct feature contrast mapped through decoder to hidden neurons")


def collect_calibration(model, loader, device):
    activations, mistakes, groups = [], [], []
    model.eval()
    with torch.no_grad():
        for x, y, g in loader:
            x, y = x.to(device), y.to(device)
            h = model.forward_hidden(x)
            pred = model.classifier(h).argmax(-1)
            activations.append(h.cpu())
            mistakes.append((pred != y).cpu())
            groups.append(g.cpu())
    return torch.cat(activations), torch.cat(mistakes), torch.cat(groups)


def mistake_gradient_pruning(model, cal_loader, budget, device="cpu", iterative=False, step_size=4, **kwargs):
    model = model.to(device)
    model.eval()
    if iterative:
        remaining = int(budget)
        extra = []
        while remaining > 0:
            step = min(step_size, remaining)
            scores = mistake_gradient_scores(model, cal_loader, device)
            available = torch.ones(model.hidden.out_features, dtype=torch.bool)
            if model.hidden_mask is not None:
                available = model.hidden_mask.detach().cpu().bool().clone()
            available_indices = torch.nonzero(available).flatten()
            available_scores = scores[available_indices]
            ranked = torch.argsort(available_scores, descending=True)
            indices = available_indices[ranked[:step]].tolist()
            keep = available.clone()
            keep[indices] = False
            model.set_hidden_mask(torch.nonzero(keep).flatten())
            extra.append(indices)
            remaining -= step
    else:
        scores = mistake_gradient_scores(model, cal_loader, device)
        indices = torch.argsort(scores, descending=True).tolist()[:budget]
        keep = _as_keep(model, indices, budget)
        model.set_hidden_mask(keep)
        extra = indices

    name = "iterative_mistake_gradient" if iterative else "oneshot_mistake_gradient"
    return make_result(model, int(budget), method_name=name, kind="track1_pruning",
                       uses_group_labels=False, modifies_backbone=True,
                       extra={"pruned_indices": extra})


def mistake_gradient_scores(model, cal_loader, device):
    model.train()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    scores = torch.zeros(model.hidden.out_features, device=device)
    for x, y, _ in cal_loader:
        x, y = x.to(device), y.to(device)
        h = model.forward_hidden(x)
        logits = model.classifier(h)
        pred = logits.argmax(-1)
        mistakes = pred != y
        if mistakes.any():
            loss = criterion(logits[mistakes], y[mistakes])
            grad = torch.autograd.grad(loss, h, retain_graph=False)[0]
            scores += (h.detach() * grad).abs().sum(0)
    model.eval()
    return scores.detach().cpu()


def magnitude_pruning(model, cal_loader, budget, device="cpu", **kwargs):
    del cal_loader
    incoming = model.hidden.weight.detach().norm(p=2, dim=1).cpu()
    outgoing = model.classifier.weight.detach().norm(p=2, dim=0).cpu()
    scores = incoming + outgoing
    indices = torch.argsort(scores, descending=False).tolist()[:budget]
    keep = _as_keep(model, indices, budget)
    model.set_hidden_mask(keep)
    return make_result(model, int(budget), method_name="magnitude_l2", kind="track1_pruning",
                       uses_group_labels=False, modifies_backbone=True,
                       notes="Lower L2 norm hidden neurons first")


def dcwp_pruning(model, cal_loader, budget, device="cpu", **kwargs):
    """Straight DCWP-style weight-correlation baseline placeholder.

    This implementation should be replaced with the team's canonical DCWP
    source/pseudocode if they cite the Park et al. paper. It uses calibration
    mistake gradients and hidden-activation covariance without group labels.
    """
    model.train()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    covariance = torch.zeros(model.hidden.out_features, device=device)
    for x, y, _ in cal_loader:
        x, y = x.to(device), y.to(device)
        h = model.forward_hidden(x)
        logits = model.classifier(h)
        mistakes = logits.argmax(-1) != y
        if mistakes.any():
            loss = criterion(logits[mistakes], y[mistakes])
            grad = torch.autograd.grad(loss, h)[0]
            covariance += (h.detach() - h.detach().mean(0)).pow(2).sum(0)
            covariance += grad.pow(2).sum(0)
    indices = torch.argsort(covariance.detach().cpu(), descending=True).tolist()[:budget]
    keep = _as_keep(model, indices, budget)
    model.set_hidden_mask(keep)
    model.eval()
    return make_result(model, int(budget), method_name="dcwp", kind="track1_pruning",
                       uses_group_labels=False, modifies_backbone=True,
                       notes="DCWP placeholder: mistake-gradient/activation variance reweighting")
