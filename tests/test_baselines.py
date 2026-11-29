import json
import unittest

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from sae_debias.baselines.all_tracks.jtt import error_set, jtt
from sae_debias.baselines._head import (
    balanced_acc,
    balanced_group_indices,
    collect_features,
    install_head,
    worst_group_acc,
)
from sae_debias.baselines.track2.afr import afr_sweep, afr_weights, install_afr
from sae_debias.baselines.track2.dfr import _as_head, dfr
from sae_debias.baselines.track2.leace import apply_leace, leace_edit
from sae_debias.baselines.track2.neurontune import biased_dims, neurontune, spuriousness_scores


class Stub(nn.Module):
    """'Hidden features' are the inputs; the classifier starts out using the spurious feature (x1)."""

    def __init__(self, spurious_weight=5.0):
        super().__init__()
        self.classifier = nn.Linear(2, 2)
        with torch.no_grad():
            self.classifier.weight.copy_(torch.tensor([[0.0, -spurious_weight], [0.0, spurious_weight]]))
            self.classifier.bias.zero_()

    def forward_hidden(self, x):
        return x

    def forward(self, x):
        return self.classifier(x)


def toy(n, corr, seed):
    """x0 = core feature (noisy, always informative); x1 = spurious, agrees with y `corr` of the time."""
    g = torch.Generator().manual_seed(seed)
    y = torch.randint(0, 2, (n,), generator=g)
    s = torch.where(torch.rand(n, generator=g) < corr, y, 1 - y)
    x0 = (2 * y - 1).float() + 0.6 * torch.randn(n, generator=g)
    x1 = (2 * s - 1).float() + 0.1 * torch.randn(n, generator=g)
    return TensorDataset(torch.stack([x0, x1], 1), y, 2 * y + s)


def loader(ds):
    return DataLoader(ds, batch_size=256, shuffle=False)


def wga_on(model, ds):
    x, y, g = ds.tensors
    with torch.no_grad():
        return worst_group_acc(model(x).argmax(-1) == y, g)


FIT, STOP, TEST = toy(4000, 0.95, 2), toy(4000, 0.95, 3), toy(4000, 0.5, 9)


class HeadHelperTests(unittest.TestCase):
    def test_install_head_folds_standardization(self):
        torch.manual_seed(0)
        W, b = torch.randn(2, 2), torch.randn(2)
        mu, sigma = torch.tensor([0.5, -1.0]), torch.tensor([2.0, 0.5])
        model = Stub()
        install_head(model, W, b, mu, sigma)
        h = torch.randn(10, 2)
        with torch.no_grad():
            self.assertTrue(torch.allclose(model.classifier(h), ((h - mu) / sigma) @ W.T + b, atol=1e-5))

    def test_balanced_group_indices_equal_counts(self):
        groups = np.array([0] * 50 + [1] * 5 + [2] * 20 + [3] * 7)
        idx = balanced_group_indices(groups, np.random.RandomState(0))
        self.assertEqual(np.bincount(groups[idx]).tolist(), [5, 5, 5, 5])

    def test_metrics(self):
        correct = torch.tensor([True, True, False, True])
        self.assertAlmostEqual(balanced_acc(correct, torch.tensor([True, True, False, False])), 0.75)
        self.assertAlmostEqual(worst_group_acc(correct, torch.tensor([0, 0, 1, 1])), 0.5)


class AFRTests(unittest.TestCase):
    def test_weights_match_official_formula(self):
        logits = torch.tensor([[2.0, 0.0], [0.0, 2.0], [0.0, 0.0], [3.0, 0.0]])
        y = torch.tensor([0, 0, 1, 1])
        p = torch.softmax(logits.double(), -1)[torch.arange(4), y]
        expected = torch.exp(-4.0 * p)
        for c in (0, 1):
            expected[y == c] *= 4 / (y == c).sum()
        expected = expected / expected.sum()
        self.assertTrue(torch.allclose(afr_weights(logits, y, 4.0), expected.float(), atol=1e-6))
        w0 = afr_weights(logits, y, 0.0)                      # gamma=0 -> pure class balance
        self.assertAlmostEqual(w0[y == 0].sum().item(), 0.5, places=6)

    def test_afr_both_selections_and_flags(self):
        sweep = afr_sweep(Stub(spurious_weight=1.0), loader(FIT), loader(STOP),
                          gammas=(0.0, 4.0, 10.0), lambdas=(0.0, 0.1), epochs=300, lr=0.1)
        before = wga_on(Stub(spurious_weight=1.0), TEST)
        official, free = Stub(), Stub()
        r1 = install_afr(official, sweep, "val_wga")
        r2 = install_afr(free, sweep, "label_free")
        self.assertGreater(wga_on(official, TEST), before + 0.2)
        self.assertGreater(wga_on(free, TEST), before + 0.2)
        self.assertTrue(r1["meta"]["uses_group_labels"])      # official: group labels for selection
        self.assertFalse(r2["meta"]["uses_group_labels"])
        self.assertEqual((r1["meta"]["method_name"], r2["meta"]["method_name"]), ("afr", "afr_label_free"))
        self.assertGreaterEqual(r1["extra"]["selected"]["epoch"], 1)
        json.dumps(r1["extra"]); json.dumps(r2["extra"])


class DFRTests(unittest.TestCase):
    def test_binary_head_conversion_matches_sklearn_predict(self):
        rng = np.random.RandomState(0)
        X, y = rng.randn(200, 3), rng.randint(0, 2, 200)
        lr = LogisticRegression(penalty="l1", C=0.5, solver="liblinear").fit(X, y)
        W, b = _as_head(lr.coef_, lr.intercept_, n_classes=2)
        ours = (torch.tensor(X) @ W.T + b).argmax(-1).numpy()
        self.assertTrue((ours == lr.predict(X)).all())

    def test_multiclass_one_vs_rest_head_matches_sklearn_predict(self):
        from sae_debias.baselines.track2.dfr import _fit
        rng = np.random.RandomState(0)
        X = rng.randn(400, 5)
        y = np.argmax(X[:, :4] + 0.3 * rng.randn(400, 4), axis=1)          # 4 classes
        m, W, b = _fit(0.5, X, y, n_classes=4)
        ours = (X @ W.T + b).argmax(1)
        self.assertTrue((ours == m.predict(X)).all())
        self.assertEqual(W.shape, (4, 5))

    def test_dfr_recovers_core_feature(self):
        model = Stub()
        before = wga_on(model, TEST)
        res = dfr(model, loader(FIT), loader(STOP), loader(FIT), n_classes=2, num_retrains=5)
        self.assertGreater(wga_on(model, TEST), before + 0.2)
        w = model.classifier.weight
        self.assertGreater((w[1, 0] - w[0, 0]).abs().item(), (w[1, 1] - w[0, 1]).abs().item())
        self.assertEqual(res["meta"]["kind"], "reference")
        self.assertTrue(res["meta"]["uses_group_labels"] and res["meta"]["is_reference_row"])
        self.assertIn(res["extra"]["selected"]["C"], (1.0, 0.7, 0.3, 0.1, 0.07, 0.03, 0.01))
        json.dumps(res["extra"])

    def test_dead_feature_does_not_blow_up(self):
        X, y, g = FIT.tensors
        dead = TensorDataset(torch.cat([X, torch.zeros(len(X), 1)], 1), y, g)   # constant 0 feature
        model = Stub()
        model.classifier = nn.Linear(3, 2)
        res = dfr(model, loader(dead), loader(dead), loader(dead), n_classes=2, num_retrains=2)
        self.assertTrue(torch.isfinite(model.classifier.weight).all())
        self.assertLess(model.classifier.weight[:, 2].abs().max().item(), 1e3)


class NeuronTuneTests(unittest.TestCase):
    def test_scores_follow_official_definition(self):
        # class 0: correct rows have dim0 = 1, misclassified rows have dim0 = 5 -> delta = +4 (biased)
        H = torch.tensor([[1.0, 2.0], [1.0, 2.0], [5.0, 2.0], [5.0, 2.0],    # class 0
                          [3.0, 1.0], [3.0, 1.0]])                           # class 1, all correct
        y = torch.tensor([0, 0, 0, 0, 1, 1])
        pred = torch.tensor([0, 0, 1, 1, 1, 1])
        s = spuriousness_scores(H, y, pred, n_classes=2)
        self.assertTrue(np.allclose(s[0], [4.0, 0.0]))
        self.assertTrue(np.allclose(s[1], [0.0, 0.0]))      # no mistakes -> mis median falls back to cor
        self.assertEqual(biased_dims(s).tolist(), [0])

    def test_abs_is_applied(self):
        H = torch.tensor([[-5.0], [1.0]])
        s = spuriousness_scores(H, torch.tensor([0, 0]), torch.tensor([1, 0]), n_classes=1)
        self.assertTrue(np.allclose(s[0], [4.0]))            # |-5| - |1|

    def test_runs_selects_by_sfit_and_masks_weights(self):
        model = Stub(spurious_weight=1.0)
        res = neurontune(model, loader(FIT), loader(STOP), n_classes=2, epoch=3, num_batches=20)
        cks = res["extra"]["checkpoints"]
        self.assertEqual(len(cks), 3)                         # evaluated after every even pass
        self.assertEqual(res["extra"]["selected"]["sfit"], max(c["sfit"] for c in cks))
        masked = res["extra"]["selected"]["masked_dims"]
        if masked:
            self.assertTrue(torch.all(model.classifier.weight[:, masked] == 0))
        self.assertFalse(res["meta"]["uses_group_labels"])
        json.dumps(res["extra"])


class JTTTests(unittest.TestCase):
    def test_error_set_is_misclassified_training_examples(self):
        torch.manual_seed(0)
        errs = error_set(lambda: nn.Linear(2, 2), FIT, T=3, seed=0, lr=1e-2)   # toy model needs a few epochs
        x, y, g = FIT.tensors
        self.assertGreater(len(errs), 0)
        self.assertLess(len(errs), len(y) // 2)
        minority = ((g == 1) | (g == 2)).numpy()
        self.assertGreater(minority[errs].mean(), minority.mean())      # errors concentrate on minority

    def test_jtt_improves_wga_and_is_a_reference_row(self):
        erm = nn.Linear(2, 2)
        torch.manual_seed(0)
        opt = torch.optim.Adam(erm.parameters(), lr=1e-2, weight_decay=1e-4)
        for _ in range(5):
            for xb, yb, _ in DataLoader(FIT, batch_size=128, shuffle=True):
                opt.zero_grad(); nn.functional.cross_entropy(erm(xb), yb).backward(); opt.step()
        res = jtt(lambda: nn.Linear(2, 2), FIT, loader(STOP), t_grid=(3,), up_weights=(20, 50),
                  epochs=5, lr=1e-2)
        self.assertGreater(wga_on(res["model"], TEST), wga_on(erm, TEST) + 0.05)
        self.assertEqual(res["meta"]["kind"], "reference")
        self.assertTrue(res["meta"]["is_reference_row"] and res["meta"]["uses_group_labels"])
        self.assertIn(res["extra"]["selected"]["up_weight"], (20, 50))
        self.assertEqual(len(res["extra"]["configs"]), 2)
        json.dumps(res["extra"])


class LEACETests(unittest.TestCase):
    def test_official_leace_removes_linear_correlation(self):
        torch.manual_seed(4)
        X = torch.randn(3000, 8)
        z = (X[:, 0] + 0.5 * X[:, 1] + 0.3 * torch.randn(3000) > 0).long()
        X[:, 7] = 0.0                                         # dead neuron
        A, c = leace_edit(X, z)
        Xe = X @ A.T + c
        self.assertFalse(torch.isnan(Xe).any())
        corr = lambda M: torch.stack([torch.corrcoef(torch.stack([M[:, j], z.float()]))[0, 1]
                                      for j in range(7)]).abs().max().item()
        self.assertGreater(corr(X), 0.5)
        self.assertLess(corr(Xe), 0.05)

    def test_apply_leace_is_an_oracle(self):
        model = Stub()
        res = apply_leace(model, loader(FIT), lambda g: g % 2, concept_name="color")
        self.assertEqual(res["meta"]["kind"], "concept_oracle")
        self.assertTrue(res["meta"]["uses_concept_labels"])
        self.assertEqual(res["meta"]["method_name"], "leace_color")
        self.assertGreater(wga_on(model, TEST), wga_on(Stub(), TEST))


if __name__ == "__main__":
    unittest.main()
