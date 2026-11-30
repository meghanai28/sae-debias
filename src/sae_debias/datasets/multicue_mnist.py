"""Multi-Shortcut MNIST (Phase 2).

Every image belongs to exactly one *slice*. Slice 0 is "clean" (no cue), and
each other slice carries one shortcut cue type (tint, patch, border, stripes,
dots). The cue's value is tied to the label.

Label modes
-----------
binary=True (default, matches the team's Phase 1):  y = 1 if digit < 5 else 0.
    Each cue has 2 values, chosen to look as different as possible
    (e.g. red vs blue tint, top-left vs bottom-right patch).
binary=False:  y = digit (10 classes). Each cue has 10 values, one per class.

Either way the cue predicts the WHOLE label. That is what makes it a real
shortcut: Phase 1's original cue only predicted parity (1 bit of 10 classes),
so the CNN ignored it in favor of digit shape.

Correlation
-----------
    train / cal:  cue value == label with probability `rho_train` (default 0.98,
                  same as Phase 1),
                  otherwise a uniformly random *other* value.
    test:         cue value == label with probability `rho_test` (default 0.10),
                  so ~90% of cued test images are bias-conflicting. (For 10
                  classes, 0.10 is the same as a uniformly random cue.)

Input noise (same as Phase 1): fixed Gaussian pixel noise with std `noise_std`
(default 0.3) is added to every image AFTER the cue is drawn, so digit shape is
harder to read than the cues. Pixel values are not clipped, matching Phase 1.

Group IDs (eval only, never passed to pruning methods):
    group = 2 * slice + aligned        (aligned = 1 if cue value == label)
    clean slice 0 has no cue, so it is always group 0.

Calibration data: a held-out 10k split of the MNIST training set with the
*training* correlation, so mistake-driven methods see real held-out mistakes.
`core.stopping.split_cal_dataset` then halves it into score / stop loaders.
"""

from __future__ import annotations

import colorsys
from pathlib import Path

import torch
from torch.utils.data import Dataset
from torchvision import datasets

CUE_NAMES = ["tint", "patch", "border", "stripes", "dots"]
CACHE_VERSION = 3

# In binary mode, cue value 0/1 is drawn with these two of the 10 render styles,
# picked to be maximally different from each other.
BINARY_STYLES = {
    "tint": (0, 6),      # red vs blue
    "patch": (0, 9),     # top-left vs bottom-right
    "border": (0, 1),    # top vs bottom
    "stripes": (0, 5),   # horizontal vs vertical (same spacing)
    "dots": (0, 1),      # two different dot watermarks
}


# ----------------------------------------------------------------------------
# Cue renderers. Each takes gray digits `d` [N,28,28] in [0,1] and render-style
# indices `v` [N] in 0..9 and returns RGB images [N,3,28,28] in [0,1].
# ----------------------------------------------------------------------------

def _gray(d: torch.Tensor) -> torch.Tensor:
    return d.unsqueeze(1).repeat(1, 3, 1, 1)


def _tint(d, v):
    # 10 evenly spaced, fully saturated hues; the digit stroke takes the color.
    palette = torch.tensor([colorsys.hsv_to_rgb(i / 10, 1.0, 1.0) for i in range(10)])
    color = palette[v]                                   # [N,3]
    return d.unsqueeze(1) * color[:, :, None, None]


def _patch_masks() -> torch.Tensor:
    # 4x4 white square at one of 10 spots: 5 along the top edge, 5 along the bottom.
    masks = torch.zeros(10, 28, 28)
    xs = [0, 6, 12, 18, 24]
    for i, x in enumerate(xs):
        masks[i, 0:4, x:x + 4] = 1.0
        masks[5 + i, 24:28, x:x + 4] = 1.0
    return masks


def _border_masks() -> torch.Tensor:
    # 2px lines on a subset of sides: 4 single sides + 6 pairs = 10 patterns.
    sides = {
        "top": (slice(0, 2), slice(None)),
        "bottom": (slice(26, 28), slice(None)),
        "left": (slice(None), slice(0, 2)),
        "right": (slice(None), slice(26, 28)),
    }
    names = list(sides)
    subsets = [[s] for s in names] + [
        [a, b] for i, a in enumerate(names) for b in names[i + 1:]
    ]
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
        masks[i] = on[:, None].expand(28, 28)            # horizontal
        masks[5 + i] = on[None, :].expand(28, 28)        # vertical
    return masks


def _dot_masks(density: float = 0.08, intensity: float = 0.5) -> torch.Tensor:
    # One fixed sparse dot pattern per value ("watermark"). Fixed seed, so the
    # templates are identical across experiment seeds; only assignment varies.
    g = torch.Generator().manual_seed(12345)
    return (torch.rand(10, 28, 28, generator=g) < density).float() * intensity


def _overlay(masks: torch.Tensor):
    def render(d, v):
        return _gray(torch.maximum(d, masks[v]))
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

def _sample_cue_values(labels, rho, num_values, gen):
    """Cue = label w.p. rho, else a uniformly random OTHER value."""
    n = len(labels)
    aligned = torch.rand(n, generator=gen) < rho
    offset = torch.randint(1, num_values, (n,), generator=gen)   # never 0 -> never equals label
    return torch.where(aligned, labels, (labels + offset) % num_values)


def build_multicue(digits, digit_labels, *, rho, num_cues, include_clean, seed, binary=True,
                   noise_std=0.0):
    """Return dict of tensors: images, labels, groups, slices, cue_values, aligned, digits."""
    if num_cues > len(CUE_NAMES):
        raise ValueError(f"Only {len(CUE_NAMES)} cues implemented: {CUE_NAMES}. Add renderers for more.")
    gen = torch.Generator().manual_seed(seed)
    n = len(digit_labels)
    d = digits.float() / 255.0
    digit_labels = digit_labels.long()
    labels = (digit_labels < 5).long() if binary else digit_labels   # Phase 1: 1 = digit 0-4
    num_values = 2 if binary else 10

    # Slice 0 = clean (optional); slices 1..num_cues = one cue type each.
    first = 0 if include_clean else 1
    slices = torch.randint(first, num_cues + 1, (n,), generator=gen)
    cue_values = _sample_cue_values(labels, rho, num_values, gen)

    images = torch.empty(n, 3, 28, 28)
    clean = slices == 0
    images[clean] = _gray(d[clean])
    for s, name in enumerate(CUE_NAMES[:num_cues], start=1):
        m = slices == s
        style = torch.tensor(BINARY_STYLES[name])[cue_values[m]] if binary else cue_values[m]
        images[m] = RENDERERS[name](d[m], style)

    if noise_std > 0:
        # Fixed per-image Gaussian noise, added after the cue (same as Phase 1).
        images = images + noise_std * torch.randn(images.shape, generator=gen)

    aligned = (cue_values == labels) & ~clean
    groups = 2 * slices + aligned.long()
    cue_values = torch.where(clean, torch.full_like(cue_values, -1), cue_values)
    return {
        "images": images, "labels": labels, "groups": groups, "slices": slices,
        "cue_values": cue_values, "aligned": aligned, "digits": digit_labels,
    }


class MultiCueMNIST(Dataset):
    """Yields (x, y, group) like ColoredMNIST. Extra tensors are for analysis only."""

    def __init__(self, tensors: dict, cue_names: list[str], binary: bool):
        self.images = tensors["images"]
        self.labels = tensors["labels"]
        self.groups = tensors["groups"]
        self.slices = tensors["slices"]
        self.cue_values = tensors["cue_values"]
        self.aligned = tensors["aligned"]
        self.digits = tensors["digits"]
        self.cue_names = cue_names
        self.binary = binary
        self.num_classes = 2 if binary else 10

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, i):
        return self.images[i], self.labels[i], self.groups[i]

    def group_name(self, g: int) -> str:
        s, a = divmod(int(g), 2)
        if s == 0:
            return "clean"
        return f"{self.cue_names[s - 1]}_{'aligned' if a else 'conflict'}"


def load_multicue_mnist(
    root: str = "./data",
    seed: int = 0,
    num_cues: int = 5,
    rho_train: float = 0.98,
    rho_test: float = 0.10,
    noise_std: float = 0.3,
    binary: bool = True,
    include_clean: bool = True,
    cal_size: int = 10_000,
):
    """Return (train, cal, test) MultiCueMNIST datasets. Cached to disk per config."""
    cache = Path(root) / "multicue_cache" / (
        f"v{CACHE_VERSION}_seed{seed}_k{num_cues}_rho{rho_train}_test{rho_test}_noise{noise_std}"
        f"_{'bin' if binary else 'ten'}_clean{int(include_clean)}_cal{cal_size}.pt"
    )
    cue_names = CUE_NAMES[:num_cues]
    if cache.exists():
        blob = torch.load(cache)
    else:
        train_raw = datasets.MNIST(root=root, train=True, download=True)
        test_raw = datasets.MNIST(root=root, train=False, download=True)

        # Held-out calibration split carved from the training set.
        perm = torch.randperm(len(train_raw.targets), generator=torch.Generator().manual_seed(seed))
        cal_idx, train_idx = perm[:cal_size], perm[cal_size:]

        kw = dict(num_cues=num_cues, include_clean=include_clean, binary=binary, noise_std=noise_std)
        blob = {
            "train": build_multicue(train_raw.data[train_idx], train_raw.targets[train_idx],
                                    rho=rho_train, seed=seed, **kw),
            "cal": build_multicue(train_raw.data[cal_idx], train_raw.targets[cal_idx],
                                  rho=rho_train, seed=seed + 500, **kw),
            "test": build_multicue(test_raw.data, test_raw.targets,
                                   rho=rho_test, seed=seed + 1000, **kw),
        }
        cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save(blob, cache)

    return tuple(MultiCueMNIST(blob[k], cue_names, binary) for k in ("train", "cal", "test"))


def save_preview(dataset: MultiCueMNIST, path: str, per_value: int = 4) -> None:
    """Grid: one row per cue slice. Binary: `per_value` aligned examples of label 0,
    then of label 1. Ten-class: one example per cue value 0..9. Last row: clean images."""
    from torchvision.utils import save_image

    values = [0] * per_value + [1] * per_value if dataset.binary else list(range(10))
    tiles = []
    for s in range(1, len(dataset.cue_names) + 1):
        used: dict[int, int] = {}
        for v in values:
            idx = torch.nonzero((dataset.slices == s) & (dataset.cue_values == v)).flatten()
            k = used.get(v, 0)
            used[v] = k + 1
            tiles.append(dataset.images[idx[k]] if len(idx) > k else torch.zeros(3, 28, 28))
    clean_idx = torch.nonzero(dataset.slices == 0).flatten()[: len(values)]
    tiles += [dataset.images[i] for i in clean_idx]
    save_image(torch.stack(tiles).clamp(0, 1), path, nrow=len(values), padding=2, pad_value=0.5)


def data_fingerprint(train: MultiCueMNIST, cal: MultiCueMNIST, test: MultiCueMNIST) -> str:
    """Short hash of all images, labels and groups (same idea as Phase 1's). Log it with every
    run so results from different machines can be checked to use identical data."""
    import hashlib

    m = hashlib.sha256()
    for ds in (train, cal, test):
        for arr in (ds.images, ds.labels, ds.groups):
            m.update(arr.contiguous().numpy().tobytes())
    return m.hexdigest()[:16]