"""Tests for Multi-Shortcut MNIST. Run from the repo root with:  python -m pytest -v tests/

Most tests use small fake "digits" so they run in about a second. The last test
loads real MNIST and is skipped automatically if ./data/MNIST isn't there.
Tests marked with both modes run once for binary labels and once for 10-class.
"""

from pathlib import Path

import pytest
import torch

from sae_debias.datasets.multicue_mnist import (
    BINARY_STYLES,
    CUE_NAMES,
    RENDERERS,
    build_multicue,
    data_fingerprint,
    load_multicue_mnist,
)

N = 20_000
MODES = pytest.mark.parametrize("binary", [True, False], ids=["binary", "ten_class"])


@pytest.fixture(scope="module")
def fake():
    g = torch.Generator().manual_seed(0)
    digits = (torch.rand(N, 28, 28, generator=g) * 255).to(torch.uint8)
    labels = torch.randint(0, 10, (N,), generator=g)
    return digits, labels


def build(fake, rho=0.995, seed=0, include_clean=True, binary=True):
    digits, labels = fake
    return build_multicue(digits, labels, rho=rho, num_cues=5,
                          include_clean=include_clean, seed=seed, binary=binary)


# 1. Basic shape and value checks: the CNN expects [N,3,28,28] floats in [0,1].
@MODES
def test_shapes_and_range(fake, binary):
    out = build(fake, binary=binary)
    assert out["images"].shape == (N, 3, 28, 28)
    assert out["images"].min() >= 0 and out["images"].max() <= 1
    assert out["labels"].dtype == torch.long


# 2. Binary labels follow the Phase 1 convention: digit < 5 -> 1, else 0.
def test_binary_label_rule(fake):
    out = build(fake, binary=True)
    assert torch.equal(out["labels"], (out["digits"] < 5).long())
    assert set(out["labels"].unique().tolist()) == {0, 1}


# 3. The core property: train cues agree with the label ~rho of the time.
@MODES
def test_train_alignment_matches_rho(fake, binary):
    out = build(fake, rho=0.95, binary=binary)
    cued = out["slices"] > 0
    frac = out["aligned"][cued].float().mean().item()
    assert abs(frac - 0.95) < 0.01, frac


# 4. Test split: only ~10% aligned, so the shortcut mostly points the wrong way.
@MODES
def test_test_split_mostly_conflicting(fake, binary):
    out = build(fake, rho=0.10, binary=binary)
    cued = out["slices"] > 0
    frac = out["aligned"][cued].float().mean().item()
    assert abs(frac - 0.10) < 0.01, frac


# 5. Conflicting examples must never accidentally match the label.
@MODES
def test_conflicting_cue_never_equals_label(fake, binary):
    out = build(fake, rho=0.5, binary=binary)
    conflict = (out["slices"] > 0) & ~out["aligned"]
    assert (out["cue_values"][conflict] != out["labels"][conflict]).all()


# 6. Group IDs follow the documented formula: group = 2*slice + aligned.
@MODES
def test_group_formula(fake, binary):
    out = build(fake, binary=binary)
    assert torch.equal(out["groups"], 2 * out["slices"] + out["aligned"].long())
    clean = out["slices"] == 0
    assert (out["groups"][clean] == 0).all()
    assert (out["cue_values"][clean] == -1).all()


# 7. Clean images carry no cue: all 3 channels are identical gray.
def test_clean_slice_is_plain_gray(fake):
    img = build(fake)["images"]
    img = img[build(fake)["slices"] == 0]
    assert torch.equal(img[:, 0], img[:, 1]) and torch.equal(img[:, 1], img[:, 2])


# 8. Slices are roughly balanced (6 slices -> ~1/6 each).
def test_slices_roughly_balanced(fake):
    counts = torch.bincount(build(fake)["slices"], minlength=6).float() / N
    assert ((counts - 1 / 6).abs() < 0.02).all(), counts


# 9. include_clean=False means no slice 0 at all.
def test_no_clean_slice_option(fake):
    assert (build(fake, include_clean=False)["slices"] > 0).all()


# 10. Same seed -> identical data; different seed -> different data (reproducibility).
def test_seed_determinism(fake):
    a, b, c = build(fake, seed=3), build(fake, seed=3), build(fake, seed=4)
    assert torch.equal(a["images"], b["images"])
    assert not torch.equal(a["slices"], c["slices"])


# 11. Every cue's 10 render styles look different. If two looked identical,
#     the model couldn't tell them apart and the cue would be a weaker shortcut.
@pytest.mark.parametrize("name", CUE_NAMES)
def test_cue_styles_are_distinguishable(name):
    blank = torch.zeros(10, 28, 28) + (0.5 if name == "tint" else 0.0)
    flat = RENDERERS[name](blank, torch.arange(10)).flatten(1)
    for i in range(10):
        for j in range(i + 1, 10):
            assert not torch.allclose(flat[i], flat[j]), f"{name}: styles {i} and {j} look identical"


# 12. Binary mode uses two DIFFERENT styles per cue.
@pytest.mark.parametrize("name", CUE_NAMES)
def test_binary_styles_differ(name):
    a, b = BINARY_STYLES[name]
    assert a != b


# 13. Gaussian input noise: changes pixels, but leaves labels/cues/groups untouched.
def test_input_noise(fake):
    digits, labels = fake
    kw = dict(rho=0.98, num_cues=5, include_clean=True, seed=0)
    plain = build_multicue(digits, labels, noise_std=0.0, **kw)
    noisy = build_multicue(digits, labels, noise_std=0.3, **kw)
    assert torch.equal(plain["groups"], noisy["groups"])
    resid = (noisy["images"] - plain["images"]).std().item()
    assert abs(resid - 0.3) < 0.01, resid


# 14. Integration: real MNIST, real splits. Checks sizes, labels, and caching.
@pytest.mark.skipif(not Path("data/MNIST").exists(), reason="MNIST not downloaded")
def test_real_mnist_splits():
    train, cal, test = load_multicue_mnist("./data", seed=0)
    assert (len(train), len(cal), len(test)) == (50_000, 10_000, 10_000)
    assert train.num_classes == 2
    x, y, g = train[0]
    assert x.shape == (3, 28, 28) and int(y) in (0, 1)
    train2, cal2, test2 = load_multicue_mnist("./data", seed=0)   # second load hits the cache
    assert torch.equal(train.images, train2.images)
    assert data_fingerprint(train, cal, test) == data_fingerprint(train2, cal2, test2)
