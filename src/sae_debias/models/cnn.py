"""Two-layer CNN and hidden-neuron activation utilities."""

from __future__ import annotations

import torch
from torch import nn


class ShortcutCNN(nn.Module):
    def __init__(self, hidden_dim: int = 128, num_classes: int = 10) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=5, padding=2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=5, padding=2)
        self.pool = nn.MaxPool2d(2)
        self.flatten = nn.Flatten()
        self.hidden = nn.Linear(64 * 7 * 7, hidden_dim)
        self.relu = nn.ReLU()
        self.classifier = nn.Linear(hidden_dim, num_classes)
        self.hidden_mask: torch.Tensor | None = None

    def forward_hidden(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        h = self.relu(self.hidden(self.flatten(x)))
        if self.hidden_mask is not None:
            h = h * self.hidden_mask.to(h.device)
        return h

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.forward_hidden(x)
        return self.classifier(h)

    def set_hidden_mask(self, keep_indices: list[int] | torch.Tensor) -> None:
        device = next(self.parameters()).device
        keep = torch.as_tensor(keep_indices, dtype=torch.long, device=device)
        mask = torch.zeros(self.hidden.out_features, dtype=self.hidden.weight.dtype, device=device)
        mask[keep] = 1.0
        self.hidden_mask = mask

    def clear_hidden_mask(self) -> None:
        self.hidden_mask = None


def hidden_activations(model: nn.Module, loader, device: str, max_batches: int | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    model.eval()
    activations, mistakes, groups = [], [], []
    with torch.no_grad():
        for batch_index, (x, y, g) in enumerate(loader):
            x, y = x.to(device), y.to(device)
            h = model.forward_hidden(x)
            pred = model.classifier(h).argmax(dim=-1)
            activations.append(h.detach().cpu())
            mistakes.append((pred != y).detach().cpu())
            groups.append(g.detach().cpu())
            if max_batches is not None and batch_index + 1 >= max_batches:
                break
    return torch.cat(activations), torch.cat(mistakes), torch.cat(groups)
