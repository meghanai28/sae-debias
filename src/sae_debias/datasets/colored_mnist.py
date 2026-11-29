"""Colored MNIST dataset utilities (binary label, clean labels, noisy inputs).

Label: y = 1 if digit < 5 else 0. Labels are never flipped.
Color: red (0) / blue (1). In train/cal, color == y for `correlation` (98%) of
images; in test only 10%, so a color-reliant model fails there.
Input difficulty: fixed Gaussian pixel noise (std `noise_std`) is added after
coloring, so digit shape is harder to read than color.
Group labels are diagnostic only: group = 2 * y + color
(groups 0 and 3: color matches label; groups 1 and 2: color conflicts).
"""

from __future__ import annotations

import torch
from torch.utils.data import Dataset, Subset
from torchvision import datasets, transforms

NUM_CLASSES = 2


class ColoredMNIST(Dataset):
    def __init__(
        self,
        mnist: Dataset,
        train: bool,
        correlation: float = 0.98,
        noise_std: float = 0.0,
        seed: int = 0,
        transform=None,
    ) -> None:
        self.mnist = mnist
        self.train = train
        self.correlation = correlation
        self.noise_std = noise_std
        self.seed = seed
        self.transform = transform
        generator = torch.Generator().manual_seed(seed)

        images, labels, colors, groups = [], [], [], []
        for image, digit in mnist:
            y = int(int(digit) < 5)   # 1 for digits 0-4, 0 for digits 5-9
            correlated = torch.rand((), generator=generator).item() < correlation
            color = y if correlated else 1 - y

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

            if noise_std > 0:
                # Fixed per-image noise (drawn once here), added after coloring:
                # shape gets harder to read; color stays an image-wide signal.
                rgb = rgb + noise_std * torch.randn(rgb.shape, generator=generator)

            images.append(rgb)
            labels.append(y)
            colors.append(color)
            groups.append(2 * y + color)

        self.images = torch.stack(images)
        self.labels = torch.tensor(labels, dtype=torch.long)
        self.colors = torch.tensor(colors, dtype=torch.long)
        self.groups = torch.tensor(groups, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int):
        return self.images[index], self.labels[index], self.groups[index]


def load_colored_mnist(
    root: str,
    seed: int = 0,
    cal_size: int = 10_000,
    train_corr: float = 0.98,
    test_corr: float = 0.10,
    noise_std: float = 0.3,
):
    """Returns (train, cal, test).

    cal is held out from the 60k MNIST training images and shares the training
    color correlation (98%). Use it to score neurons and to decide when to stop,
    never to train the CNN.
    """
    train_raw = datasets.MNIST(root=root, train=True, download=True)
    test_raw = datasets.MNIST(root=root, train=False, download=True)
    full_train = ColoredMNIST(train_raw, train=True, correlation=train_corr,
                              noise_std=noise_std, seed=seed)
    test = ColoredMNIST(test_raw, train=False, correlation=test_corr,
                        noise_std=noise_std, seed=seed + 1000)

    split_gen = torch.Generator().manual_seed(seed + 2000)
    perm = torch.randperm(len(full_train), generator=split_gen).tolist()
    cal = Subset(full_train, perm[:cal_size])
    train = Subset(full_train, perm[cal_size:])
    return train, cal, test


def data_fingerprint(train: Subset, cal: Subset, test: ColoredMNIST) -> str:
    """Short hash of the images, labels, groups and train/cal split. Logged with every run so
    results from different machines can be checked to use identical data (`summarize` warns)."""
    import hashlib

    import numpy as np

    full = train.dataset
    m = hashlib.sha256()
    for arr in (full.images, full.labels, full.groups, test.images, test.labels, test.groups):
        m.update(np.ascontiguousarray(arr.numpy()).tobytes())
    m.update(np.asarray(train.indices, dtype=np.int64).tobytes())
    m.update(np.asarray(cal.indices, dtype=np.int64).tobytes())
    return m.hexdigest()[:16]
