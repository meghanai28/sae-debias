"""Top-k sparse autoencoder (SAE) for the CNN's hidden-neuron activations.

Two training recipes (`train_topk_sae(..., recipe=...)`):

  "topk_auxk" (default): the standard Top-k SAE recipe of Gao et al. (2024), "Scaling and
      evaluating sparse autoencoders", with EleutherAI `sparsify` conventions for the
      details the paper does not fix at this small scale:
        - pre-encoder bias b_pre, initialized to the data mean (the paper uses the
          geometric median): z = TopK(ReLU(W_enc (x - b_pre) + b_enc)), x_hat = W_dec z + b_pre
        - decoder columns kept at unit norm (renormalized after every optimizer step)
        - encoder weights initialized as the transpose of the decoder
        - AuxK loss against dead latents: a latent is dead if it has not fired during the
          last `dead_after` training examples (default: one pass over the data); the top
          `aux_k` (default d_in // 2) dead latents reconstruct the main residual
          e = x - x_hat:  L = ||x - x_hat||^2 + aux_alpha * ||e - W_dec z_aux||^2, aux_alpha = 1/32
  "basic": the original recipe (no b_pre, no decoder normalization, no AuxK). Kept so
      earlier results can be reproduced and as an ablation (it leaves most latents dead).

`sae_health()` reports the fraction of variance explained and how many latents are alive.
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
from torch import nn

RECIPES = ("topk_auxk", "basic")


class TopKSAE(nn.Module):
    def __init__(self, input_dim: int, latent_dim: int, k: int, pre_bias: bool = False) -> None:
        super().__init__()
        self.encoder = nn.Linear(input_dim, latent_dim, bias=True)
        self.decoder = nn.Linear(latent_dim, input_dim, bias=False)
        self.k = k
        self.b_pre = nn.Parameter(torch.zeros(input_dim)) if pre_bias else None

    def pre_activations(self, x: torch.Tensor) -> torch.Tensor:
        """Encoder output before ReLU / top-k."""
        return self.encoder(x - self.b_pre if self.b_pre is not None else x)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        z = torch.relu(self.pre_activations(x))
        if self.k >= z.shape[-1]:
            return z
        values, indices = torch.topk(z, k=self.k, dim=-1)
        sparse = torch.zeros_like(z)
        sparse.scatter_(-1, indices, values)
        return sparse

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        out = self.decoder(z)
        return out + self.b_pre if self.b_pre is not None else out

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x)
        return self.decode(z), z


def sae_feature_attribution(model: nn.Module, sae: TopKSAE, loader, device="cpu",
                            return_neuron_routing: bool = False):
    """Attribution of each SAE feature to the loss on calibration MISTAKES (activation x gradient,
    as in attribution patching / Sparse Feature Circuits, Marks et al. 2024).

    With h = W_dec z + b_pre + err (the SAE error term held fixed), dL/dz_f = (dL/dh) . d_f, and
    zero-ablating feature f changes the summed mistake loss by about -z_f (dL/dh . d_f). So
        score_f = sum over mistakes of z_f * (dL/dh . d_f)
    and a large POSITIVE score means removing feature f lowers the loss on mistakes.

    With return_neuron_routing=True also returns, for each hidden neuron n, the part of the
    harmful features' (score_f > 0) attribution that flows through n:
        route_n = sum over mistakes, harmful f of z_f W_dec[n, f] (dL/dh_n)
    (sum_n route_n = sum of the positive feature scores). Two passes over `loader`.
    """
    model.eval()
    sae.eval()
    crit = nn.CrossEntropyLoss(reduction="sum")
    W_dec = sae.decoder.weight.detach()                         # [hidden, features]

    def mistake_grads():
        for x, y, _ in loader:
            x, y = x.to(device), y.to(device)
            h = model.forward_hidden(x).detach().requires_grad_(True)
            logits = model.classifier(h)
            mis = logits.argmax(-1) != y
            if not mis.any():
                continue
            g = torch.autograd.grad(crit(logits[mis], y[mis]), h)[0][mis].detach()
            with torch.no_grad():
                z = sae.encode(h[mis].detach())
            yield z, g

    scores = torch.zeros(W_dec.shape[1], device=device)
    for z, g in mistake_grads():
        scores += (z * (g @ W_dec)).sum(0)
    if not return_neuron_routing:
        return scores.cpu()

    harmful = scores > 0
    route = torch.zeros(W_dec.shape[0], device=device)
    for z, g in mistake_grads():
        contrib = z[:, harmful] @ W_dec[:, harmful].T            # harmful features' part of h
        route += (contrib * g).sum(0)
    return scores.cpu(), route.cpu()


@torch.no_grad()
def _normalize_decoder(sae: TopKSAE) -> None:
    w = sae.decoder.weight                       # [input_dim, latent_dim]: columns are features
    w.div_(w.norm(dim=0, keepdim=True).clamp_min(1e-8))


@torch.no_grad()
def sae_health(sae: TopKSAE, activations: torch.Tensor, device: str = "cpu", batch_size: int = 4096) -> Dict:
    """Fraction of variance explained (FVE) and latent usage on `activations`."""
    sae.eval()
    sq_err, fired = 0.0, torch.zeros(sae.encoder.out_features, dtype=torch.bool)
    for i in range(0, len(activations), batch_size):
        x = activations[i:i + batch_size].to(device)
        recon, z = sae(x)
        sq_err += ((x - recon) ** 2).sum().item()
        fired |= (z > 0).any(0).cpu()
    total = ((activations - activations.mean(0)) ** 2).sum().item()
    n = int(fired.sum())
    return {"fve": 1.0 - sq_err / max(total, 1e-12), "alive_latents": n,
            "dead_latents": int(len(fired) - n), "dead_fraction": float(1 - n / len(fired))}


def train_topk_sae(
    activations: torch.Tensor,
    latent_dim: int = 512,
    k: int = 16,
    epochs: int = 30,
    batch_size: int = 512,
    lr: float = 1e-3,
    weight_decay: float = 1e-6,
    seed: int = 0,
    device: str = "cpu",
    recipe: str = "topk_auxk",
    aux_k: Optional[int] = None,
    aux_alpha: float = 1.0 / 32,
    dead_after: Optional[int] = None,
) -> tuple[TopKSAE, dict]:
    if recipe not in RECIPES:
        raise ValueError(f"recipe must be one of {RECIPES}, got {recipe!r}")
    torch.manual_seed(seed)
    input_dim = activations.shape[-1]
    auxk_on = recipe == "topk_auxk"
    sae = TopKSAE(input_dim, latent_dim, k, pre_bias=auxk_on).to(device)
    aux_k = (input_dim // 2) if aux_k is None else aux_k
    dead_after = len(activations) if dead_after is None else dead_after

    if auxk_on:
        with torch.no_grad():
            sae.b_pre.copy_(activations.mean(0).to(device))
            _normalize_decoder(sae)
            sae.encoder.weight.copy_(sae.decoder.weight.T)
            sae.encoder.bias.zero_()

    optimizer = torch.optim.Adam(sae.parameters(), lr=lr, weight_decay=weight_decay)
    loader = torch.utils.data.DataLoader(activations, batch_size=batch_size, shuffle=True)
    since_fired = torch.zeros(latent_dim, dtype=torch.long, device=device)
    history = []

    for epoch in range(1, epochs + 1):
        sae.train()
        running, running_aux = 0.0, 0.0
        for batch in loader:
            batch = batch.to(device)
            pre = sae.pre_activations(batch)
            z = torch.relu(pre)
            if sae.k < z.shape[-1]:
                values, indices = torch.topk(z, k=sae.k, dim=-1)
                z = torch.zeros_like(z).scatter_(-1, indices, values)
            recon = sae.decode(z)
            loss = nn.functional.mse_loss(recon, batch)

            aux_loss = torch.zeros((), device=device)
            if auxk_on:
                since_fired += batch.size(0)
                since_fired[(z > 0).any(0)] = 0
                dead = since_fired > dead_after
                n_dead = int(dead.sum())
                if n_dead > 0 and aux_k > 0:
                    masked = pre.masked_fill(~dead, float("-inf"))
                    a_vals, a_idx = torch.topk(masked, k=min(aux_k, n_dead), dim=-1)
                    z_aux = torch.zeros_like(pre).scatter_(-1, a_idx, torch.relu(a_vals))
                    residual = (batch - recon).detach()
                    aux_loss = nn.functional.mse_loss(sae.decoder(z_aux), residual)
                    loss = loss + aux_alpha * aux_loss

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            if auxk_on:
                _normalize_decoder(sae)
            running += nn.functional.mse_loss(recon, batch).item() * batch.size(0)
            running_aux += aux_loss.item() * batch.size(0)
        entry = {"epoch": epoch, "mse": running / len(activations)}
        if auxk_on:
            entry.update({"aux_mse": running_aux / len(activations),
                          "dead_latents": int((since_fired > dead_after).sum())})
        history.append(entry)

    return sae, {"history": history, "recipe": recipe, "health": sae_health(sae, activations, device),
                 "n_train_activations": int(len(activations)),
                 **({"aux_k": aux_k, "aux_alpha": aux_alpha, "dead_after": dead_after} if auxk_on else {})}
