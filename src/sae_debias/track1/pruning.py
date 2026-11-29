"""Track 1 pruning methods.

Group labels are unused for scoring. Mistake sets are derived
from calibration predictions and are the only supervision used for pruning.

Every one-shot method is split into a scorer and a thin pruning wrapper.
Scorers share the signature `(model, cal_loader, device="cpu", layers=("hidden",), **kwargs)`
and return a CPU tensor with one score per prunable unit of `layers` (conv1 channels, conv2
channels, hidden neurons; global order from track1.units), where a HIGHER score means
"prune this unit first". `stopping.py` consumes the scorers directly. With the default
layers=("hidden",) the scores are exactly the original per-hidden-neuron scores.
The fixed-budget `*_pruning` wrappers (used by `run`) prune hidden neurons only.
"""

from __future__ import annotations

import torch
from torch import nn

from sae_debias.core.interfaces import make_result
from sae_debias.models.sae import sae_feature_attribution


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

def sae_neuron_scores(model, cal_loader, device="cpu", *, sae, rule="attribution", signed=True, **kwargs):
    """SAE-guided neuron scores for the hidden layer (higher = prune first).

    rule="attribution" (default): attribution patching on SAE features (Marks et al. 2024;
    see models.sae.sae_feature_attribution). Features whose removal lowers the loss on
    calibration mistakes are "harmful"; each neuron is scored by how much of the harmful
    features' attribution flows through it.
    rule="contrast" (ablation): the earlier rule, mean SAE code on mistakes minus on correct
    examples, mapped through the decoder. signed=True keeps only features MORE active on
    mistakes and keeps decoder signs; signed=False is the legacy |decoder * diff| score.
    """
    layers = tuple(kwargs.get("layers", ("hidden",)))
    if rule == "attribution":
        _, route = sae_feature_attribution(model, sae, cal_loader, device, return_neuron_routing=True)
        return _hidden_only(model, route, layers)
    if rule != "contrast":
        raise ValueError(f"rule must be 'attribution' or 'contrast', got {rule!r}")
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
    return _hidden_only(model, neuron_scores, layers)


def _hidden_only(model, hidden_scores: torch.Tensor, layers) -> torch.Tensor:
    """The SAE lives on the hidden layer: conv units get -inf (never chosen by SAE guidance)."""
    if tuple(layers) == ("hidden",):
        return hidden_scores
    sizes = model.layer_sizes()
    parts = [hidden_scores if layer == "hidden" else torch.full((sizes[layer],), float("-inf"))
             for layer in layers]
    return torch.cat(parts)


def mistake_gradient_scores(model, cal_loader, device="cpu", signed=True, layers=("hidden",), **kwargs):
    """First-order (Taylor) effect of zeroing each unit on the loss on calibration mistakes.

    Zeroing unit u (a hidden neuron, or a whole conv channel map) changes the summed mistake
    loss by about -sum(a_u * dL/da_u) over its activations, so signed=True (default) scores
    sum(a * dL/da): large POSITIVE = pruning lowers loss on mistakes; negative = the unit
    supports the right label. The score is in loss units for every layer, so units from
    different layers can be ranked together (Taylor criterion, Molchanov et al. 2017/2019).
    signed=False: legacy |a * dL/da| score (ablation only).
    """
    layers = tuple(layers)
    model.train()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    sizes = model.layer_sizes()
    scores = {layer: torch.zeros(sizes[layer], device=device) for layer in layers}
    for x, y, _ in cal_loader:
        x, y = x.to(device), y.to(device)
        acts = model.forward_units(x)
        logits = model.classifier(acts["hidden"])
        mistakes = logits.argmax(-1) != y
        if mistakes.any():
            loss = criterion(logits[mistakes], y[mistakes])
            grads = torch.autograd.grad(loss, [acts[layer] for layer in layers], retain_graph=False)
            for layer, g in zip(layers, grads):
                contrib = acts[layer].detach() * g
                contrib = contrib if signed else contrib.abs()
                scores[layer] += contrib.sum(dim=[d for d in range(contrib.dim()) if d != 1])
    model.eval()
    return torch.cat([scores[layer] for layer in layers]).detach().cpu()


def magnitude_scores(model, cal_loader=None, device="cpu", layers=("hidden",), **kwargs):
    """Negated incoming + outgoing L2 weight norm per unit (smallest norm = highest score).

    hidden neuron: hidden-layer row + classifier column; conv1 channel: its filter + the conv2
    weights reading it; conv2 channel: its filter + the hidden weights reading its 7x7 map.
    Norms are not comparable across layers, so with several layers each layer is divided by
    its own mean (with one layer this does not change the ranking).
    """
    hpos = model.hidden.in_features // model.conv2.out_channels          # 7*7 positions per conv2 channel
    norms = {
        "conv1": model.conv1.weight.detach().flatten(1).norm(dim=1)
                 + model.conv2.weight.detach().transpose(0, 1).flatten(1).norm(dim=1),
        "conv2": model.conv2.weight.detach().flatten(1).norm(dim=1)
                 + model.hidden.weight.detach().view(model.hidden.out_features, -1, hpos).transpose(0, 1).flatten(1).norm(dim=1),
        "hidden": model.hidden.weight.detach().norm(p=2, dim=1) + model.classifier.weight.detach().norm(p=2, dim=0),
    }
    layers = tuple(layers)
    if len(layers) == 1:
        return -norms[layers[0]].cpu()
    return torch.cat([-(norms[layer] / norms[layer].mean()) for layer in layers]).cpu()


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

def sae_guided_pruning(model, cal_loader, budget, sae, device="cpu", rule="attribution", signed=True, **kwargs):
    scores = sae_neuron_scores(model, cal_loader, device, sae=sae, rule=rule, signed=signed)
    indices = _prune_top(model, scores, budget)
    note = ("SAE feature attribution on mistakes, routed to hidden neurons" if rule == "attribution" else
            "SAE mistake-vs-correct code contrast mapped through decoder"
            f" ({'signed' if signed else 'legacy abs'})")
    return make_result(model, len(indices), method_name="topk_sae_guided", kind="track1_pruning",
                       uses_group_labels=False, modifies_backbone=True,
                       extra={"pruned_indices": indices, "sae_rule": rule}, notes=note)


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
