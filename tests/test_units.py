import unittest

import torch
from torch.utils.data import DataLoader, TensorDataset

from sae_debias.models.cnn import ShortcutCNN
from sae_debias.track1.pruning import magnitude_scores, mistake_gradient_scores
from sae_debias.track1.stopping import iterative_prune_with_stopping, prune_along_ranking
from sae_debias.track1.units import LAYERS, apply_pruned, describe, parse_layers, total_units, unit_table


def setup(n=64, seed=0):
    torch.manual_seed(seed)
    model = ShortcutCNN(num_classes=2)
    data = TensorDataset(torch.randn(n, 3, 28, 28), torch.randint(0, 2, (n,)), torch.randint(0, 4, (n,)))
    return model, DataLoader(data, batch_size=16, shuffle=False)


class CNNMaskTests(unittest.TestCase):
    def test_forward_hidden_unchanged_without_masks(self):
        model, _ = setup()
        x = torch.randn(4, 3, 28, 28)
        with torch.no_grad():
            a = model.pool(torch.relu(model.conv1(x)))
            a = model.pool(torch.relu(model.conv2(a)))
            expected = torch.relu(model.hidden(model.flatten(a)))
            self.assertTrue(torch.allclose(model.forward_hidden(x), expected))

    def test_conv_channel_mask_zeroes_that_channel(self):
        model, _ = setup()
        model.set_unit_mask("conv1", [i for i in range(32) if i != 5])
        with torch.no_grad():
            acts = model.forward_units(torch.randn(2, 3, 28, 28))
        self.assertTrue(torch.all(acts["conv1"][:, 5] == 0))
        self.assertTrue(acts["conv1"][:, 4].abs().sum() > 0)
        model.clear_masks()
        self.assertIsNone(model.conv1_mask)

    def test_hidden_api_still_works(self):
        model, _ = setup()
        model.set_hidden_mask([0, 1])
        self.assertEqual(int(model.hidden_mask.sum()), 2)
        with self.assertRaises(ValueError):
            model.set_unit_mask("fc9", [0])


class UnitIndexTests(unittest.TestCase):
    def test_parse_and_table(self):
        self.assertEqual(parse_layers("hidden, conv1"), ("conv1", "hidden"))     # network order
        with self.assertRaises(ValueError):
            parse_layers("conv3")
        model, _ = setup()
        self.assertEqual(total_units(model, LAYERS), 32 + 64 + 128)
        table = unit_table(model, LAYERS)
        self.assertEqual((table[0], table[32], table[96]), (("conv1", 0), ("conv2", 0), ("hidden", 0)))

    def test_apply_and_describe(self):
        model, _ = setup()
        apply_pruned(model, [0, 33, 96, 97], LAYERS)          # conv1:0, conv2:1, hidden:0, hidden:1
        self.assertEqual(int((model.conv1_mask == 0).sum()), 1)
        self.assertEqual(int((model.conv2_mask == 0).sum()), 1)
        self.assertEqual(torch.nonzero(model.hidden_mask == 0).flatten().tolist(), [0, 1])
        d = describe(model, [0, 33, 96, 97], LAYERS)
        self.assertEqual(d["pruned_per_layer"], {"conv1": 1, "conv2": 1, "hidden": 2})
        self.assertEqual(d["pruned_units"][:2], ["conv1:0", "conv2:1"])
        apply_pruned(model, [], LAYERS)
        self.assertIsNone(model.hidden_mask)


class MultiLayerScorerTests(unittest.TestCase):
    def test_gradient_scores_cover_all_layers_and_keep_hidden_scores(self):
        model, loader = setup()
        all_scores = mistake_gradient_scores(model, loader, layers=LAYERS)
        hidden_only = mistake_gradient_scores(model, loader)
        self.assertEqual(all_scores.numel(), 224)
        self.assertTrue(torch.allclose(all_scores[96:], hidden_only, atol=1e-5))

    def test_magnitude_scores(self):
        model, _ = setup()
        s = magnitude_scores(model, layers=LAYERS)
        self.assertEqual(s.numel(), 224)
        self.assertTrue(torch.isfinite(s).all())
        h = magnitude_scores(model)
        self.assertTrue(torch.equal(torch.argsort(h), torch.argsort(s[96:])))   # same order within hidden


class CrossLayerPruningTests(unittest.TestCase):
    def test_fixed_rule_prunes_top_units_across_layers(self):
        model, loader = setup()
        scores = torch.zeros(224)
        scores[[3, 40, 100]] = torch.tensor([3.0, 2.0, 1.0])  # conv1:3, conv2:8, hidden:4
        res = prune_along_ranking(model, scores, loader, "fixed", step_size=3, max_budget=3, layers=LAYERS)
        self.assertEqual(res["extra"]["pruned_per_layer"], {"conv1": 1, "conv2": 1, "hidden": 1})
        self.assertEqual(res["extra"]["pruned_units"], ["conv1:3", "conv2:8", "hidden:4"])
        self.assertEqual(float(model.conv1_mask[3]), 0.0)

    def test_minus_inf_units_never_pruned(self):
        model, loader = setup()
        scores = torch.full((224,), float("-inf"))
        scores[96:] = torch.arange(128, dtype=torch.float)        # only hidden units eligible (like SAE)
        res = prune_along_ranking(model, scores, loader, "fixed", step_size=4, max_budget=8, layers=LAYERS)
        self.assertEqual(res["extra"]["pruned_per_layer"], {"conv1": 0, "conv2": 0, "hidden": 8})

    def test_iterative_across_layers(self):
        model, loader = setup()
        res = iterative_prune_with_stopping(model, loader, loader, "fixed", step_size=4, max_budget=8,
                                            layers=LAYERS)
        self.assertEqual(sum(res["extra"]["pruned_per_layer"].values()), 8)
        self.assertEqual(len(set(res["extra"]["pruned_indices"])), 8)


if __name__ == "__main__":
    unittest.main()
