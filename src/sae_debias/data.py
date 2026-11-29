"""Colored MNIST dataset utilities.

Group labels are diagnostic only: group = 2 * (label mod 2) + color_id.
The color id 0/1 is binary. In training, color follows the label parity in
95% of samples; in test, this correlation is reversed to 10%.
"""

from __future__ import annotations

import torch
from torch.utils.data import Dataset
from torchvision import datasets, transforms


class ColoredMNIST(Dataset):
    def __init__(
        self,
        mnist: Dataset,
        train: bool,
        correlation: float = 0.95,
        seed: int = 0,
        transform=None,
    ) -> None:
        self.mnist = mnist
        self.train = train
        self.correlation = correlation
        self.seed = seed
        self.transform = transform
        generator = torch.Generator().manual_seed(seed)

        images, labels, colors, groups = [], [], [], []
        for image, label in mnist:
            y = int(label)
            target_color = y % 2
            correlated = torch.rand((), generator=generator).item() < correlation
            color = target_color if correlated else 1 - target_color

            image = transforms.functional.to_tensor(image)
            # Two-color RGB rendering: keep grayscale digits and recolor only the object.
            rgb = image.repeat(3, 1, 1)
            if color == 0:
                rgb[0] = 0.25 + 0.75 * image[0]  # red
                rgb[1] = 0.05 * image[0]
                rgb[2] = 0.05 * image[0]
            else:
                rgb[0] = 0.05 * image[0]
                rgb[1] = 0.05 * image[0]
                rgb[2] = 0.25 + 0.75 * image[0]  # blue

            images.append(rgb)
            labels.append(y)
            colors.append(color)
            groups.append(2 * target_color + color)

        self.images = torch.stack(images)
        self.labels = torch.tensor(labels, dtype=torch.long)
        self.colors = torch.tensor(colors, dtype=torch.long)
        self.groups = torch.tensor(groups, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int):
        return self.images[index], self.labels[index], self.groups[index]


def load_colored_mnist(root: str, seed: int = 0):
    train_raw = datasets.MNIST(root=root, train=True, download=True)
    test_raw = datasets.MNIST(root=root, train=False, download=True)
    train = ColoredMNIST(train_raw, train=True, correlation=0.95, seed=seed)
    test = ColoredMNIST(test_raw, train=False, correlation=0.10, seed=seed + 1000)
    return train, test
