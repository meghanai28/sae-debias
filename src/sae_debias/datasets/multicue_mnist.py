"""Multi-Shortcut MNIST (Phase 2): LfF Colored MNIST generalized to 5 disjoint shortcut cues.

Phase 1 (datasets/colored_mnist.py) is LfF Colored MNIST: one cue (stroke color) whose
value is tied to the digit. Phase 2 keeps every LfF setting and spreads the shortcut over
several cue TYPES:

  - label = digit (10 classes)
  - every image belongs to one slice: slice 0 = clean (no cue), slices 1..5 = one cue type
    each: tint, patch, border, stripes, dots. Each cue type has 10 values, one per class.
  - tint IS the LfF cue: LfF's palette (LFF_COLORS), per-image color jitter set by
    `severity`, uint8 quantization, exactly as colored_mnist.py
  - cue values come from LfF's own allocation (lff_attr_labels): within each class a
    fraction `train_corr` (0.98) gets the class's own value, the rest the 9 other values in
    equal shares. Test uses `test_corr` = 0.10, i.e. every value equally likely.
  - no pixel noise by default (`noise_std`, LfF has none)

Groups (diagnostic only; never used by label-free methods) follow the registry convention
of datasets/__init__.py:  group = N_ATTR * digit + cue_value,  "matched" when they agree.
Cells are pooled over cue types (cue value 3 on a tint image and on a patch image are the
same cell), so WGA is a min over the same 100 (digit, value) cells as Phase 1, each with
~80+ test images. Clean images have no cue and are placed in their digit's matched cell.
The per-cue breakdown (which cue type each image has) is kept on the dataset itself
(`slices`, `cue_values`, `aligned`), see `cue_info` and phase2/cli.py.

Splits match colored_mnist.py: the 60k MNIST training images are built, then split with a
seeded permutation (seed + 2000) into train and a held-out calibration set (`cal_size`)
with the same correlation; core.stopping.split_cal_dataset halves cal into score / stop.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, Subset
from torchvision import datasets

from sae_debias.datasets.colored_mnist import LFF_COLOR_STD, LFF_COLORS, lff_attr_labels

NAME = "Multi-Shortcut MNIST (LfF-style, 5 cues)"
NUM_CLASSES = 10
N_ATTR = 10            # registry interface: values per cue type
CUE_NAMES = ["tint", "patch", "border", "stripes", "dots"]
CACHE_VERSION = 5


# ----------------------------------------------------------------------------
# Cue renderers. Each takes raw digits `raw` [N,28,28] in 0..255 (float), cue values
# `v` [N] in 0..9 and a torch.Generator, and returns RGB images [N,3,28,28] in [0,1].
# ----------------------------------------------------------------------------

def _gray(raw: torch.Tensor) -> torch.Tensor:
    return (raw / 255.0).unsqueeze(1).repeat(1, 3, 1, 1)


def _tint(raw, v, gen, severity):
    """LfF coloring, same as colored_mnist.ColoredMNIST: class color + N(0, std^2) jitter,
    clamped, multiplied into the stroke, quantized like the official uint8 code."""
    n = len(v)
    jitter = LFF_COLOR_STD[severity] * torch.randn(n, 3, 1, 1, generator=gen)
    color = (LFF_COLORS[v].view(n, 3, 1, 1) + jitter).clamp(0.0, 1.0)
    return torch.floor(color * raw.unsqueeze(1)) / 255.0


def _patch_masks() -> torch.Tensor:
    # 4x4 white square at one of 10 spots: 5 along the top edge, 5 along the bottom.
    masks = torch.zeros(10, 28, 28)
    for i, x in enumerate([0, 6, 12, 18, 24]):
        masks[i, 0:4, x:x + 4] = 1.0
        masks[5 + i, 24:28, x:x + 4] = 1.0
    return masks


def _border_masks() -> torch.Tensor:
    # 2px lines on a subset of sides: 4 single sides + 6 pairs = 10 patterns.
    sides = {"top": (slice(0, 2), slice(None)), "bottom": (slice(26, 28), slice(None)),
             "left": (slice(None), slice(0, 2)), "right": (slice(None), slice(26, 28))}
    names = list(sides)
    subsets = [[s] for s in names] + [[a, b] for i, a in enumerate(names) for b in names[i + 1:]]
    masks = torch.zeros(10, 28, 28)
    for i, subset in enumerate(subsets):
        for s in subset:
            masks[i][sides[s]] = 1.0
    return masks


def _stripe_masks(intensity: float = 0.35) -> torch.Tensor:
    # Faint background stripes: {horizontal, vertical} x period {3,4,5,6,7}.
    masks = torch.zeros(10, 28, 28)
    idx = torch.arange(28)
    for i, period in enumerate([3, 4, 5, 6, 7]):
        on = (idx % period == 0).float() * intensity
        masks[i] = on[:, None].expand(28, 28)
        masks[5 + i] = on[None, :].expand(28, 28)
    return masks


def _dot_masks(density: float = 0.08, intensity: float = 0.5) -> torch.Tensor:
    # One fixed sparse dot pattern per value ("watermark"); identical across seeds.
    g = torch.Generator().manual_seed(12345)
    return (torch.rand(10, 28, 28, generator=g) < density).float() * intensity


def _overlay(masks: torch.Tensor):
    def render(raw, v, gen=None, severity=None):
        return torch.maximum(raw / 255.0, masks[v]).unsqueeze(1).repeat(1, 3, 1, 1)
    return render


RENDERERS = {
    "tint": _tint,
    "patch": _overlay(_patch_masks()),
    "border": _overlay(_border_masks()),
    "stripes": _overlay(_stripe_masks()),
    "dots": _overlay(_dot_masks()),
}


# ----------------------------------------------------------------------------
# Dataset
# ----------------------------------------------------------------------------

class MultiCueMNIST(Dataset):
    """One full MNIST split with cues. Items are (image, label, group) like ColoredMNIST.
    `slices`, `cue_values`, `aligned` are kept for analysis only."""

    def __init__(self, mnist, correlation: float = 0.98, severity: int = 4, noise_std: float = 0.0,
                 seed: int = 0, num_cues: int = 5, include_clean: bool = True) -> None:
        if severity not in LFF_COLOR_STD:
            raise ValueError(f"severity must be one of {sorted(LFF_COLOR_STD)}, got {severity}")
        if not 1 <= num_cues <= len(CUE_NAMES):
            raise ValueError(f"num_cues must be 1..{len(CUE_NAMES)}, got {num_cues}")
        gen = torch.Generator().manual_seed(seed)
        digits = torch.as_tensor(mnist.targets).long()
        raw = torch.as_tensor(mnist.data).float()
        n = len(digits)

        cue_values = lff_attr_labels(digits, correlation)          # LfF's exact allocation
        first = 0 if include_clean else 1
        slices = torch.randint(first, num_cues + 1, (n,), generator=gen)

        images = torch.empty(n, 3, 28, 28)
        clean = slices == 0
        images[clean] = _gray(raw[clean])
        for s, name in enumerate(CUE_NAMES[:num_cues], start=1):
            m = slices == s
            images[m] = RENDERERS[name](raw[m], cue_values[m], gen, severity)
        if noise_std > 0:
            images = images + noise_std * torch.randn(images.shape, generator=gen)

        aligned = (cue_values == digits) & ~clean
        attr = torch.where(clean, digits, cue_values)              # clean -> its digit's matched cell
        self.correlation, self.severity, self.noise_std, self.seed = correlation, severity, noise_std, seed
        self.cue_names = CUE_NAMES[:num_cues]
        self.images = images
        self.labels = digits
        self.groups = N_ATTR * digits + attr
        self.slices = slices
        self.cue_values = torch.where(clean, torch.full_like(cue_values, -1), cue_values)
        self.aligned = aligned

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int):
        return self.images[index], self.labels[index], self.groups[index]


def _base_and_indices(ds):
    """Unwrap (possibly nested) Subsets: return (MultiCueMNIST, index tensor into it)."""
    idx = None
    while isinstance(ds, Subset):
        sub = torch.as_tensor(ds.indices, dtype=torch.long)
        idx = sub if idx is None else sub[idx]
        ds = ds.dataset
    if idx is None:
        idx = torch.arange(len(ds))
    return ds, idx


def cue_info(ds) -> dict:
    """Per-item analysis tensors (slices, cue_values, aligned, labels) for a dataset, a Subset
    of one, or a Subset of a Subset (e.g. the score/stop halves of cal), in item order."""
    base, idx = _base_and_indices(ds)
    return {"slices": base.slices[idx], "cue_values": base.cue_values[idx], "aligned": base.aligned[idx],
            "labels": base.labels[idx], "cue_names": base.cue_names}


def load_multicue_mnist(
    root: str,
    seed: int = 0,
    cal_size: int = 10_000,
    train_corr: float = 0.98,
    test_corr: float = 0.10,
    noise_std: float = 0.0,
    severity: int = 4,
    num_cues: int = 5,
    include_clean: bool = True,
    clean_in_train: bool = True,
):
    """Returns (train, cal, test), same structure as colored_mnist.load_colored_mnist.
    The built images are cached on disk (building them takes ~10-20 s).

    clean_in_train=False: the 60k training images (train AND cal) get a cue on every image,
    like Phase 1, while test keeps its clean slice so damage to plain digit reading is still
    measured. Clean training images teach digit shape with no shortcut present, which makes
    every cue a weaker shortcut."""
    cache = Path(root) / "multicue_cache" / (
        f"v{CACHE_VERSION}_seed{seed}_k{num_cues}_corr{train_corr}_test{test_corr}"
        f"_sev{severity}_noise{noise_std}_clean{int(include_clean)}_cleantrain{int(clean_in_train)}.pt")
    if cache.exists():
        full_train, test = torch.load(cache, weights_only=False)
    else:
        train_raw = datasets.MNIST(root=root, train=True, download=True)
        test_raw = datasets.MNIST(root=root, train=False, download=True)
        kw = dict(severity=severity, noise_std=noise_std, num_cues=num_cues)
        full_train = MultiCueMNIST(train_raw, correlation=train_corr, seed=seed,
                                   include_clean=include_clean and clean_in_train, **kw)
        test = MultiCueMNIST(test_raw, correlation=test_corr, seed=seed + 1000, include_clean=include_clean, **kw)
        cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save((full_train, test), cache)

    split_gen = torch.Generator().manual_seed(seed + 2000)
    perm = torch.randperm(len(full_train), generator=split_gen).tolist()
    cal = Subset(full_train, perm[:cal_size])
    train = Subset(full_train, perm[cal_size:])
    return train, cal, test


def data_fingerprint(train: Subset, cal: Subset, test: MultiCueMNIST) -> str:
    """Short hash of images, labels, groups, cue slices and the train/cal split (logged per run)."""
    full = train.dataset
    m = hashlib.sha256()
    for arr in (full.images, full.labels, full.groups, full.slices,
                test.images, test.labels, test.groups, test.slices):
        m.update(np.ascontiguousarray(arr.numpy()).tobytes())
    m.update(np.asarray(train.indices, dtype=np.int64).tobytes())
    m.update(np.asarray(cal.indices, dtype=np.int64).tobytes())
    return m.hexdigest()[:16]


def save_preview(ds, path: str) -> None:
    """Grid: one row per cue type, columns = cue values 0..9 (aligned examples, so column v
    shows digit v); last row: clean images."""
    from torchvision.utils import save_image

    base, _ = _base_and_indices(ds)
    tiles = []
    for s in range(1, len(base.cue_names) + 1):
        for v in range(N_ATTR):
            idx = torch.nonzero((base.slices == s) & (base.cue_values == v) & base.aligned).flatten()
            tiles.append(base.images[idx[0]] if len(idx) else torch.zeros(3, 28, 28))
    clean_idx = torch.nonzero(base.slices == 0).flatten()[:N_ATTR]
    tiles += [base.images[i] for i in clean_idx]
    save_image(torch.stack(tiles).clamp(0, 1), path, nrow=N_ATTR, padding=2, pad_value=0.5)


load = load_multicue_mnist    # registry interface (see sae_debias.datasets)