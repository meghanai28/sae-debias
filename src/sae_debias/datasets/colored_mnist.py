"""Colored MNIST as in Learning from Failure (LfF, Nam et al. 2020), also used by DCWP.

Matches the official generator (github.com/alinlab/LfF: make_dataset.py, data/colored_mnist_protocol.py):
  - label = digit (10 classes); each class has a color (LfF's official palette, LFF_COLORS)
  - the digit strokes are colored with clamp(class color + N(0, std^2), 0, 1), std set by
    `severity` (1..5 -> 0.05, 0.02, 0.01, 0.005, 0.002); background stays black; images are
    quantized to uint8 like the official code, then scaled to [0, 1]
  - within each class a fraction `correlation` keeps its own color (bias-aligned); the rest
    get the other 9 colors in equal shares, assigned deterministically exactly as LfF's
    make_attr_labels (correlation 0.98 = LfF skew 2%; LfF's grid is 5%, 2%, 1%, 0.5%)
  - test split: correlation 0.1, i.e. every color equally likely for every digit (LfF's
    unbiased "valid" split)
Optional pixel noise (`noise_std`, default 0; LfF has none).

Groups (diagnostic only; never used by label-free methods): group = 10 * digit + color.
group // 10 is the digit, group % 10 the color; a group is color-MATCHED when they agree.

Splits: the 60k MNIST training images are colored, then split with a seeded permutation
(seed + 2000) into train (CNN training) and a held-out calibration set (`cal_size`) with the
same color correlation, used only to choose edits and to stop.
"""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset, Subset
from torchvision import datasets

NAME = "LfF Colored MNIST"
NUM_CLASSES = 10
N_COLORS = 10
N_ATTR = N_COLORS      # registry interface: values of the spurious attribute (color)

# LfF's official class colors (alinlab/LfF, data/resource/colors.th), rows = class 0..9.
LFF_COLORS = torch.tensor([
    [0.983682, 0.312519, 0.168575], [0.990530, 0.915605, 0.351512], [0.672964, 0.461070, 0.579808],
    [0.783252, 0.831556, 0.601329], [0.088016, 0.777963, 0.981808], [0.321393, 0.961055, 0.446450],
    [0.024616, 0.235650, 0.758666], [0.555247, 0.101580, 0.761763], [0.207723, 0.392949, 0.018702],
    [0.833658, 0.202409, 0.266943],
])
LFF_COLOR_STD = {1: 0.05, 2: 0.02, 3: 0.01, 4: 0.005, 5: 0.002}


def lff_attr_labels(targets: torch.Tensor, aligned_ratio: float) -> torch.Tensor:
    """Exact port of LfF's make_attr_labels: a deterministic color for every example.

    Within each class, examples (in dataset order) are cut into blocks: the class's own color
    gets `aligned_ratio` of them and each other color (1 - aligned_ratio) / 9, in color order.
    """
    targets = torch.as_tensor(targets).long()
    num_classes = int(targets.max()) + 1
    counts = np.array([int((targets == c).sum()) for c in range(num_classes)])
    ratios = aligned_ratio * np.eye(num_classes) + (1 - aligned_ratio) / (num_classes - 1) * (1 - np.eye(num_classes))
    milestones = (counts[:, None] * np.cumsum(ratios, axis=1)).round()
    attrs = torch.zeros_like(targets)
    for label in range(num_classes):
        idx = torch.nonzero(targets == label).flatten()
        for rank, i in enumerate(idx.tolist()):
            attrs[i] = int(np.min(np.nonzero(milestones[label] > rank)[0]))
    return attrs


class ColoredMNIST(Dataset):
    """LfF Colored MNIST built from a torchvision MNIST split (anything with .data and .targets)."""

    def __init__(self, mnist, correlation: float = 0.98, severity: int = 4, noise_std: float = 0.0,
                 seed: int = 0) -> None:
        if severity not in LFF_COLOR_STD:
            raise ValueError(f"severity must be one of {sorted(LFF_COLOR_STD)}, got {severity}")
        g = torch.Generator().manual_seed(seed)
        digits = torch.as_tensor(mnist.targets).long()
        raw = torch.as_tensor(mnist.data).float()                          # [N, 28, 28], 0..255
        colors = lff_attr_labels(digits, correlation)
        n = len(digits)
        jitter = LFF_COLOR_STD[severity] * torch.randn(n, 3, 1, 1, generator=g)
        color_rgb = (LFF_COLORS[colors].view(n, 3, 1, 1) + jitter).clamp(0.0, 1.0)
        images = torch.floor(color_rgb * raw.unsqueeze(1)) / 255.0        # official: np.uint8(...), then /255
        if noise_std > 0:
            images = images + noise_std * torch.randn(images.shape, generator=g)
        self.correlation, self.severity, self.noise_std, self.seed = correlation, severity, noise_std, seed
        self.images = images
        self.labels = digits
        self.colors = colors
        self.groups = N_COLORS * digits + colors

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
    noise_std: float = 0.0,
    severity: int = 4,
):
    """Returns (train, cal, test). cal is held out from the 60k MNIST training images and keeps
    the training color correlation; use it to choose edits and to stop, never to train the CNN."""
    train_raw = datasets.MNIST(root=root, train=True, download=True)
    test_raw = datasets.MNIST(root=root, train=False, download=True)
    full_train = ColoredMNIST(train_raw, correlation=train_corr, severity=severity, noise_std=noise_std, seed=seed)
    test = ColoredMNIST(test_raw, correlation=test_corr, severity=severity, noise_std=noise_std, seed=seed + 1000)

    split_gen = torch.Generator().manual_seed(seed + 2000)
    perm = torch.randperm(len(full_train), generator=split_gen).tolist()
    cal = Subset(full_train, perm[:cal_size])
    train = Subset(full_train, perm[cal_size:])
    return train, cal, test


def data_fingerprint(train: Subset, cal: Subset, test: ColoredMNIST) -> str:
    """Short hash of the images, labels, groups and train/cal split. Logged with every run so
    results from different machines can be checked to use identical data (`summarize` warns)."""
    import hashlib

    full = train.dataset
    m = hashlib.sha256()
    for arr in (full.images, full.labels, full.groups, test.images, test.labels, test.groups):
        m.update(np.ascontiguousarray(arr.numpy()).tobytes())
    m.update(np.asarray(train.indices, dtype=np.int64).tobytes())
    m.update(np.asarray(cal.indices, dtype=np.int64).tobytes())
    return m.hexdigest()[:16]


load = load_colored_mnist    # registry interface (see sae_debias.datasets)
