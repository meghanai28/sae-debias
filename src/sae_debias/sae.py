"""Top-k sparse autoencoder for hidden-neuron activations."""

from __future__ import annotations

import torch
from torch import nn


class TopKSAE(nn.Module):
    def __init__(self, input_dim: int, latent_dim: int, k: int) -> None:
        super().__init__()
        self.encoder = nn.Linear(input_dim, latent_dim, bias=True)
        self.decoder = nn.Linear(latent_dim, input_dim, bias=False)
        self.k = k

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        z = torch.relu(self.encoder(x))
        if self.k >= z.shape[-1]:
            return z
        values, indices = torch.topk(z, k=self.k, dim=-1)
        sparse = torch.zeros_like(z)
        sparse.scatter_(-1, indices, values)
        return sparse

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x)
        return self.decoder(z), z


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
) -> tuple[TopKSAE, dict]:
    torch.manual_seed(seed)
    sae = TopKSAE(activations.shape[-1], latent_dim, k).to(device)
    optimizer = torch.optim.Adam(sae.parameters(), lr=lr, weight_decay=weight_decay)
    loader = torch.utils.data.DataLoader(activations, batch_size=batch_size, shuffle=True)
    history = []

    for epoch in range(1, epochs + 1):
        sae.train()
        running = 0.0
        for batch in loader:
            batch = batch.to(device)
            reconstructed, _ = sae(batch)
            loss = nn.functional.mse_loss(reconstructed, batch)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            running += loss.item() * batch.size(0)
        mse = running / len(activations)
        history.append({"epoch": epoch, "mse": mse})

    return sae, {"history": history}
