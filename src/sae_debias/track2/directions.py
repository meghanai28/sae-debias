"""Track 2 direction finders.

Each finder returns a tensor `D` of shape [r, hidden_dim]: rows are directions
in the CNN's hidden-activation space, MOST important first. The projection step
removes span(D[:rank]) for a chosen rank, so order matters.

Label-free finders use only calibration mistakes (class labels + the model's
own predictions); group labels are never read. Shared signature, mirroring
the Track 1 scorers: `(model, cal_loader, device="cpu", *, max_rank, **kwargs)`.
"""

from __future__ import annotations

import torch
from torch import nn

from sae_debias.models.cnn import hidden_activations
from sae_debias.models.sae import sae_feature_attribution


def _unit_rows(D: torch.Tensor) -> torch.Tensor:
    return D / D.norm(dim=1, keepdim=True).clamp_min(1e-12)


def _empty(hidden_dim: int) -> torch.Tensor:
    return torch.zeros(0, hidden_dim)


def mean_diff_directions(model: nn.Module, cal_loader, device="cpu", **kwargs) -> torch.Tensor:
    """Rank-1: mean hidden activation on mistakes minus mean on correct examples."""
    acts, mistakes, _ = hidden_activations(model, cal_loader, device)
    if not mistakes.any() or mistakes.all():
        return _empty(acts.shape[1])
    d = acts[mistakes].mean(0) - acts[~mistakes].mean(0)
    return _unit_rows(d.unsqueeze(0))


def mistake_pca_directions(model: nn.Module, cal_loader, device="cpu", *, max_rank: int = 8,
                           **kwargs) -> torch.Tensor:
    """Top principal directions of the hidden activations on MISTAKES (centered on the mistake mean)."""
    acts, mistakes, _ = hidden_activations(model, cal_loader, device)
    if mistakes.sum() < 2:
        return _empty(acts.shape[1])
    E = acts[mistakes] - acts[mistakes].mean(0)
    _, S, Vt = torch.linalg.svd(E, full_matrices=False)
    r = min(max_rank, int((S > S.max() * 1e-6).sum()))
    return Vt[:r].contiguous()


def sae_directions(model: nn.Module, cal_loader, device="cpu", *, sae, max_rank: int = 8,
                   rule: str = "attribution", **kwargs) -> torch.Tensor:
    """Unit decoder directions of the SAE features most responsible for calibration mistakes.

    rule="attribution" (default): rank features by attribution on mistakes (activation x gradient,
    Marks et al. 2024; models.sae.sae_feature_attribution) and keep features whose removal lowers
    the mistake loss (score > 0).
    rule="contrast" (ablation): the earlier rule, mean code on mistakes minus on correct examples;
    keep positive contrasts.
    """
    decoder = sae.decoder.weight.detach().cpu()                  # [hidden_dim, n_features]
    if rule == "attribution":
        score = sae_feature_attribution(model, sae, cal_loader, device)
    elif rule == "contrast":
        acts, mistakes, _ = hidden_activations(model, cal_loader, device)
        if not mistakes.any() or mistakes.all():
            return _empty(decoder.shape[0])
        with torch.no_grad():
            z = sae.encode(acts.to(device))
            m = mistakes.to(device)
            score = (z[m].mean(0) - z[~m].mean(0)).cpu()
    else:
        raise ValueError(f"rule must be 'attribution' or 'contrast', got {rule!r}")
    order = torch.argsort(score, descending=True, stable=True)
    feats = [int(f) for f in order[:max_rank] if score[f] > 0]
    if not feats:
        return _empty(decoder.shape[0])
    return _unit_rows(decoder[:, feats].T.contiguous())


def random_directions(model: nn.Module, cal_loader=None, device="cpu", *, max_rank: int = 8,
                      seed: int = 0, **kwargs) -> torch.Tensor:
    """Control: random orthonormal directions (seeded), analogous to random neuron pruning."""
    hidden_dim = model.hidden.out_features
    gen = torch.Generator().manual_seed(seed + 4000)
    G = torch.randn(hidden_dim, max_rank, generator=gen)
    Q, _ = torch.linalg.qr(G)
    return Q.T.contiguous()


FINDERS = {
    "sae": sae_directions,
    "mistake_pca": mistake_pca_directions,
    "mean_diff": mean_diff_directions,
    "random": random_directions,
}
