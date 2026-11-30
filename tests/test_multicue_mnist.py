"""Tests for Multi-Shortcut MNIST (Phase 2). Run from the repo root:  python -m pytest -v tests/

Fast tests build a small fake MNIST; tests marked `needs_mnist` use the real data and are
skipped if ./data/MNIST isn't there.
"""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from sae_debias.datasets import DATASETS
from sae_debias.datasets import multicue_mnist as mc
from sae_debias.datasets.colored_mnist import ColoredMNIST

N = 6_000
needs_mnist = pytest.mark.skipif(not Path("data/MNIST").exists(), reason="MNIST not downloaded")


@pytest.fixture(scope="module")
def fake():
    """A fake MNIST split: random uint8 'digits' with balanced labels."""
    g = torch.Generator().manual_seed(0)
    data = (torch.rand(N, 28, 28, generator=g) * 255).to(torch.uint8)
    targets = torch.arange(N) % 10
    return SimpleNamespace(data=data, targets=targets)


@pytest.fixture(scope="module")
def ds(fake):
    return mc.MultiCueMNIST(fake, correlation=0.98, seed=0)


# --- Registry and interface -------------------------------------------------------------

# 1. Registered like colored_mnist, with every field the shared CLI reads.
def test_registry_interface():
    mod = DATASETS["multicue_mnist"]
    assert mod is mc
    assert (mod.NUM_CLASSES, mod.N_ATTR) == (10, 10)
    assert callable(mod.load) and callable(mod.data_fingerprint) and isinstance(mod.NAME, str)


# 2. Items are (image [3,28,28] in [0,1], label 0..9, group) like ColoredMNIST.
def test_items_and_range(ds):
    x, y, g = ds[0]
    assert x.shape == (3, 28, 28) and 0 <= int(y) <= 9
    assert ds.images.min() >= 0 and ds.images.max() <= 1


# --- Correlation (the shortcut itself) ---------------------------------------------------

# 3. Train/cal: cues match the label for ~98% of cued images (LfF's allocation).
def test_train_correlation(ds):
    cued = ds.slices > 0
    assert abs(ds.aligned[cued].float().mean().item() - 0.98) < 0.01


# 4. Test: correlation 0.1 means every cue value equally likely -> ~10% aligned.
def test_test_split_uniform(fake):
    test = mc.MultiCueMNIST(fake, correlation=0.10, seed=1)
    cued = test.slices > 0
    assert abs(test.aligned[cued].float().mean().item() - 0.10) < 0.02


# 5. Cue values use LfF's exact allocation, the same one Phase 1's colors use.
def test_cue_values_match_lff_allocation(fake, ds):
    lff = ColoredMNIST(fake, correlation=0.98, seed=0).colors
    cued = ds.slices > 0
    assert torch.equal(ds.cue_values[cued], lff[cued])


# --- Groups ------------------------------------------------------------------------------

# 6. Groups follow the registry rule: group = N_ATTR * digit + cue value.
def test_group_formula(ds):
    cued = ds.slices > 0
    assert torch.equal(ds.groups[cued], 10 * ds.labels[cued] + ds.cue_values[cued])


# 7. Clean images go to their digit's matched cell and carry no cue value.
def test_clean_images_in_matched_cell(ds):
    clean = ds.slices == 0
    assert torch.equal(ds.groups[clean], 11 * ds.labels[clean])
    assert (ds.cue_values[clean] == -1).all() and not ds.aligned[clean].any()


# --- Cues ----------------------------------------------------------------------------------

# 8. Tint is exactly Phase 1's LfF coloring (same palette, jitter and quantization).
def test_tint_matches_phase1_formula(fake):
    raw = fake.data[:50].float()
    v = torch.arange(50) % 10
    g1, g2 = torch.Generator().manual_seed(7), torch.Generator().manual_seed(7)
    ours = mc.RENDERERS["tint"](raw, v, g1, 4)
    jitter = 0.005 * torch.randn(50, 3, 1, 1, generator=g2)
    color = (mc.LFF_COLORS[v].view(50, 3, 1, 1) + jitter).clamp(0, 1)
    assert torch.equal(ours, torch.floor(color * raw.unsqueeze(1)) / 255.0)


# 9. Each cue's 10 values look different (otherwise that cue is a weaker shortcut).
@pytest.mark.parametrize("name", mc.CUE_NAMES)
def test_cue_values_distinguishable(name):
    raw = torch.full((10, 28, 28), 128.0) if name == "tint" else torch.zeros(10, 28, 28)
    flat = mc.RENDERERS[name](raw, torch.arange(10), torch.Generator().manual_seed(0), 4).flatten(1)
    for i in range(10):
        for j in range(i + 1, 10):
            assert not torch.allclose(flat[i], flat[j]), f"{name}: values {i} and {j} look identical"


# 10. A cue competes with the digit, it never erases it: every digit pixel survives.
@pytest.mark.parametrize("name", ["patch", "border", "stripes", "dots"])
def test_cues_never_erase_the_digit(fake, name):
    raw = fake.data[:200].float()
    out = mc.RENDERERS[name](raw, torch.arange(200) % 10)
    assert (out[:, 0] >= raw / 255.0).all()


# 11. Clean images are plain gray (no color, no overlay).
def test_clean_slice_is_plain_gray(ds, fake):
    clean = torch.nonzero(ds.slices == 0).flatten()
    assert torch.equal(ds.images[clean], (fake.data[clean].float() / 255).unsqueeze(1).repeat(1, 3, 1, 1))


# --- Options --------------------------------------------------------------------------------

# 12. Slices are roughly balanced (6 slices -> ~1/6 each).
def test_slices_balanced(ds):
    counts = torch.bincount(ds.slices, minlength=6).float() / N
    assert ((counts - 1 / 6).abs() < 0.03).all(), counts


# 13. Fewer cues and no clean slice both work.
def test_num_cues_and_no_clean(fake):
    three = mc.MultiCueMNIST(fake, num_cues=3, seed=0)
    assert int(three.slices.max()) == 3 and three.cue_names == mc.CUE_NAMES[:3]
    assert (mc.MultiCueMNIST(fake, include_clean=False, seed=0).slices > 0).all()


# 14. Same seed -> identical data; different seed -> different data.
def test_seed_determinism(fake):
    a, b = mc.MultiCueMNIST(fake, seed=3), mc.MultiCueMNIST(fake, seed=3)
    c = mc.MultiCueMNIST(fake, seed=4)
    assert torch.equal(a.images, b.images) and not torch.equal(a.slices, c.slices)


# 15. cue_info follows nested Subsets (like the score/stop halves of cal) in item order.
def test_cue_info_through_nested_subsets(ds):
    from torch.utils.data import Subset

    inner = Subset(ds, [5, 9, 2, 7])
    outer = Subset(inner, [3, 0])            # -> ds items 7, 5
    info = mc.cue_info(outer)
    assert torch.equal(info["slices"], ds.slices[[7, 5]])
    assert torch.equal(info["labels"], ds.labels[[7, 5]])


# --- Real MNIST: splits and fingerprint ------------------------------------------------------

# 16. Sizes, and train/cal never share an image (no leakage).
@needs_mnist
def test_real_splits_disjoint():
    train, cal, test = mc.load("./data", 0)
    assert (len(train), len(cal), len(test)) == (50_000, 10_000, 10_000)
    assert not set(train.indices) & set(cal.indices)


# 17. Score/stop halves of cal (core.stopping) are disjoint and the stop half is unshuffled.
@needs_mnist
def test_score_stop_halves():
    from torch.utils.data import SequentialSampler

    from sae_debias.core.stopping import split_cal_dataset

    _, cal, _ = mc.load("./data", 0)
    score, stop = split_cal_dataset(cal, seed=0)
    assert not set(score.dataset.indices) & set(stop.dataset.indices)
    assert isinstance(stop.sampler, SequentialSampler)


# 18. Test WGA is well defined: all 100 cells exist and each has enough images.
@needs_mnist
def test_test_cells_big_enough():
    _, _, test = mc.load("./data", 0)
    _, counts = torch.unique(test.groups, return_counts=True)
    assert len(counts) == 100 and counts.min() >= 40, counts.min()


# 19. Fingerprint: stable on reload (cache), different for another seed.
@needs_mnist
def test_fingerprint():
    a, b, c = mc.load("./data", 0), mc.load("./data", 0), mc.load("./data", 1)
    assert mc.data_fingerprint(*a) == mc.data_fingerprint(*b) != mc.data_fingerprint(*c)