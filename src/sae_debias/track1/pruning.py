"""Track 1 neuron pruning methods.

Group labels are unused for scoring. Mistake sets are derived
from calibration predictions and are the only supervision used for pruning.

Every one-shot method is split into a scorer and a thin pruning wrapper.
Scorers share the signature `(model, cal_loader, device="cpu", **kwargs)` and
return a CPU tensor of length `model.hidden.out_features` where a HIGHER score
means "prune this neuron first". `stopping.py` consumes the scorers directly.
"""

from __future__ import annotations

import torch
from torch import nn

from sae_debias.core.interfaces import make_result


def _as_keep(model: nn.Module, pruned_indices: list[int]) -> torch.Tensor:
    keep = torch.ones(model.hidden.out_features, dtype=torch.bool)
    keep[pruned_indices] = False
    return torch.nonzero(keep).flatten()


def _prune_top(model, scores, budget):
    """Mask the `budget` highest-scoring hidden neurons; return their indices in score order."""
    indices = torch.argsort(scores, descending=True, stable=True)[:budget].tolist()
    model.set_hidden_mask(_as_keep(model, indices))
    return indices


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


# --------------------------------------------------------------------------
# Scorers (higher = prune first)
# --------------------------------------------------------------------------

def sae_neuron_scores(model, cal_loader, device="cpu", *, sae, signed=True, **kwargs):
    """SAE mistake-vs-correct code contrast, mapped through the decoder to hidden neurons.

    signed=True (default): keep only features MORE active on mistakes than on
    correct examples, and score each neuron by how much those features add to
    its activation (decoder weights keep their sign).
    signed=False: legacy |decoder * diff| score (ablation only; it also ranks
    features that are LESS active on mistakes, i.e. ones that help).
    """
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
        if signed:
            neuron_scores = (decoder * diff.clamp(min=0).unsqueeze(0)).sum(1).cpu()
        else:
            neuron_scores = (decoder * diff.unsqueeze(0)).abs().sum(1).cpu()
    return neuron_scores


def mistake_gradient_scores(model, cal_loader, device="cpu", signed=True, **kwargs):
    """First-order effect of zeroing each hidden neuron on mistake loss.

    Zeroing neuron i changes the summed mistake loss by about -h_i * dL/dh_i,
    so signed=True (default) scores sum(h * dL/dh): large POSITIVE = pruning
    lowers loss on mistakes; negative = the neuron supports the right label.
    signed=False: legacy |h * dL/dh| score (ablation only; it also prunes
    neurons that support the right label).
    """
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
            contrib = h.detach() * grad
            scores += (contrib if signed else contrib.abs()).sum(0)
    model.eval()
    return scores.detach().cpu()


def magnitude_scores(model, cal_loader=None, device="cpu", **kwargs):
    """Negated combined incoming + classifier-outgoing L2 norm (smallest norm = highest score)."""
    incoming = model.hidden.weight.detach().norm(p=2, dim=1).cpu()
    outgoing = model.classifier.weight.detach().norm(p=2, dim=0).cpu()
    return -(incoming + outgoing)


def dcwp_scores(model, cal_loader, device="cpu", **kwargs):
    """DCWP placeholder score: hidden-activation variance + mistake-gradient energy."""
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
    model.eval()
    return covariance.detach().cpu()


# --------------------------------------------------------------------------
# Pruning wrappers (shared (model, cal_loader, budget) interface)
# --------------------------------------------------------------------------

def sae_guided_pruning(model, cal_loader, budget, sae, device="cpu", signed=True, **kwargs):
    scores = sae_neuron_scores(model, cal_loader, device, sae=sae, signed=signed)
    indices = _prune_top(model, scores, budget)
    return make_result(model, len(indices), method_name="topk_sae_guided", kind="track1_pruning",
                       uses_group_labels=False, modifies_backbone=True,
                       extra={"pruned_indices": indices},
                       notes=("Top-k SAE mistake-vs-correct feature contrast mapped through decoder to hidden neurons"
                              f" ({'signed: mistake-overactive features only' if signed else 'legacy abs'})"))


def mistake_gradient_pruning(model, cal_loader, budget, device="cpu", iterative=False, step_size=4,
                             signed=True, **kwargs):
    model = model.to(device)
    model.eval()
    if iterative:
        remaining = int(budget)
        extra = []
        while remaining > 0:
            step = min(step_size, remaining)
            scores = mistake_gradient_scores(model, cal_loader, device, signed=signed)
            available =torch.ones(model.hidden.out_features, dtype=torch.bool)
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
        scores = mistake_gradient_scores(model, cal_loader, device, signed=signed)
        extra = _prune_top(model, scores, budget)

    name = "iterative_mistake_gradient" if iterative else "oneshot_mistake_gradient"
    return make_result(model, int(budget), method_name=name, kind="track1_pruning",
                       uses_group_labels=False, modifies_backbone=True,
                       extra={"pruned_indices": extra})


def magnitude_pruning(model, cal_loader, budget, device="cpu", **kwargs):
    scores = magnitude_scores(model)
    indices = _prune_top(model, scores, budget)
    return make_result(model, int(budget), method_name="magnitude_l2", kind="track1_pruning",
                       uses_group_labels=False, modifies_backbone=True,
                       extra={"pruned_indices": indices},
                       notes="Lower L2 norm hidden neurons first")


def dcwp_pruning(model, cal_loader, budget, device="cpu", **kwargs):
    """Straight DCWP-style weight-correlation baseline placeholder.

    This implementation should be replaced with the team's canonical DCWP
    source/pseudocode if they cite the Park et al. paper. It uses calibration
    mistake gradients and hidden-activation covariance without group labels.
    """
    scores = dcwp_scores(model, cal_loader, device)
    indices = _prune_top(model, scores, budget)
    return make_result(model, int(budget), method_name="dcwp", kind="track1_pruning",
                       uses_group_labels=False, modifies_backbone=True,
                       extra={"pruned_indices": indices},
                       notes="DCWP placeholder: mistake-gradient/activation variance reweighting")


# One-shot scorers for stopping.py; iterative pruning is handled separately
# because it re-scores after every step.
SCORERS = {
    "sae_guided": sae_neuron_scores,
    "oneshot_gradient": mistake_gradient_scores,
    "dcwp": dcwp_scores,
    "magnitude": magnitude_scores,
}
