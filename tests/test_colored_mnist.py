import unittest
from types import SimpleNamespace

import torch
from torch.utils.data import Subset

from sae_debias.datasets import DATASETS
from sae_debias.datasets.colored_mnist import (
    LFF_COLORS,
    ColoredMNIST,
    data_fingerprint,
    lff_attr_labels,
)


def fake_mnist(n_per_class=100, seed=0):
    """Stand-in for torchvision MNIST: uint8 [N, 28, 28] images (a white square) and digit targets."""
    g = torch.Generator().manual_seed(seed)
    targets = torch.arange(10).repeat_interleave(n_per_class)
    targets = targets[torch.randperm(len(targets), generator=g)]
    data = torch.zeros(len(targets), 28, 28, dtype=torch.uint8)
    data[:, 10:18, 10:18] = 255
    return SimpleNamespace(data=data, targets=targets)


class LfFColoredMNISTTests(unittest.TestCase):
    def test_registry(self):
        mod = DATASETS["colored_mnist"]
        self.assertEqual((mod.NUM_CLASSES, mod.N_ATTR), (10, 10))
        self.assertTrue(callable(mod.load))

    def test_attr_labels_match_lff_allocation(self):
        targets = fake_mnist(n_per_class=100).targets
        attrs = lff_attr_labels(targets, aligned_ratio=0.91)
        for c in range(10):
            counts = torch.bincount(attrs[targets == c], minlength=10)
            self.assertEqual(int(counts[c]), 91)                         # aligned share
            others = [int(counts[k]) for k in range(10) if k != c]
            self.assertEqual(others, [1] * 9)                            # (1 - 0.91) / 9 each
        # deterministic: the first aligned_ratio of each class (in dataset order) keeps its own color
        idx0 = torch.nonzero(targets == 0).flatten()
        self.assertTrue(torch.all(attrs[idx0[:91]] == 0))
        self.assertTrue(torch.equal(attrs, lff_attr_labels(targets, 0.91)))

    def test_uniform_test_split(self):
        targets = fake_mnist(n_per_class=100).targets
        attrs = lff_attr_labels(targets, aligned_ratio=0.1)
        for c in range(10):
            self.assertTrue(torch.all(torch.bincount(attrs[targets == c], minlength=10) == 10))

    def test_images_groups_and_colors(self):
        ds = ColoredMNIST(fake_mnist(), correlation=0.9, severity=5, seed=0)    # severity 5: tiny jitter
        x, y, g = ds[0]
        self.assertEqual(tuple(x.shape), (3, 28, 28))
        self.assertTrue(torch.all(ds.images[:, :, 0, 0] == 0))               # black background
        self.assertTrue(torch.equal(ds.groups, 10 * ds.labels + ds.colors))
        stroke = ds.images[:, :, 14, 14]                                     # inside the white square
        self.assertLess((stroke - LFF_COLORS[ds.colors]).abs().max().item(), 0.02)
        self.assertGreater(ds.images.max().item(), 0.5)
        self.assertLessEqual(ds.images.max().item(), 1.0)

    def test_severity_validated(self):
        with self.assertRaises(ValueError):
            ColoredMNIST(fake_mnist(n_per_class=5), severity=9)

    def test_fingerprint_changes_with_data(self):
        a = ColoredMNIST(fake_mnist(), correlation=0.9, seed=0)
        b = ColoredMNIST(fake_mnist(), correlation=0.9, seed=1)       # different color jitter
        idx = list(range(len(a)))
        fa = data_fingerprint(Subset(a, idx[100:]), Subset(a, idx[:100]), a)
        fb = data_fingerprint(Subset(b, idx[100:]), Subset(b, idx[:100]), b)
        self.assertNotEqual(fa, fb)
        self.assertEqual(fa, data_fingerprint(Subset(a, idx[100:]), Subset(a, idx[:100]), a))


if __name__ == "__main__":
    unittest.main()
