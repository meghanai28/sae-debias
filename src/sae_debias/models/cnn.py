"""Two-layer CNN with prunable units, and hidden-neuron activation utilities.

Prunable units (Track 1): conv1 channels (32), conv2 channels (64), hidden neurons (128).
A unit is pruned by a 0/1 mask on its post-ReLU activation (a whole channel map for conv
layers), applied at train and test time. `set_hidden_mask` / `clear_hidden_mask` are the
original hidden-layer API; `set_unit_mask(layer, keep)` / `clear_masks()` cover every layer.
"""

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
        self.conv1_mask: torch.Tensor | None = None
        self.conv2_mask: torch.Tensor | None = None
        self.hidden_mask: torch.Tensor | None = None

    def layer_sizes(self) -> dict:
        return {"conv1": self.conv1.out_channels, "conv2": self.conv2.out_channels,
                "hidden": self.hidden.out_features}

    @staticmethod
    def _masked(a: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        if mask is None:
            return a
        return a * mask.to(a.device).view(1, -1, *([1] * (a.dim() - 2)))

    def forward_units(self, x: torch.Tensor) -> dict:
        """Post-ReLU (masked) activations of every prunable layer: conv maps are pre-pooling."""
        a1 = self._masked(torch.relu(self.conv1(x)), self.conv1_mask)
        a2 = self._masked(torch.relu(self.conv2(self.pool(a1))), self.conv2_mask)
        h = self._masked(self.relu(self.hidden(self.flatten(self.pool(a2)))), self.hidden_mask)
        return {"conv1": a1, "conv2": a2, "hidden": h}

    def forward_hidden(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_units(x)["hidden"]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.forward_hidden(x)
        return self.classifier(h)

    def set_unit_mask(self, layer: str, keep_indices: list[int] | torch.Tensor) -> None:
        """Keep only `keep_indices` of `layer` ("conv1", "conv2" or "hidden"); zero the rest."""
        sizes = self.layer_sizes()
        if layer not in sizes:
            raise ValueError(f"layer must be one of {list(sizes)}, got {layer!r}")
        device = next(self.parameters()).device
        keep = torch.as_tensor(keep_indices, dtype=torch.long, device=device)
        mask = torch.zeros(sizes[layer], dtype=self.hidden.weight.dtype, device=device)
        mask[keep] = 1.0
        setattr(self, f"{layer}_mask", mask)

    def set_hidden_mask(self, keep_indices: list[int] | torch.Tensor) -> None:
        self.set_unit_mask("hidden", keep_indices)

    def clear_hidden_mask(self) -> None:
        self.hidden_mask = None

    def clear_masks(self) -> None:
        self.conv1_mask = self.conv2_mask = self.hidden_mask = None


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
