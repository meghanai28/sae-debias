import json
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from sae_debias.models.cnn import ShortcutCNN
from sae_debias.models.sae import TopKSAE
from sae_debias.track2.directions import (
    FINDERS,
    mean_diff_directions,
    mistake_pca_directions,
    random_directions,
    sae_directions,
)
from sae_debias.track2.projection import (
    RankEditor,
    fold_affine_edit,
    orthonormal_basis,
    project_with_stopping,
    projection_edit,
    refit_bias,
)

PATCH = "sae_debias.track2.directions.hidden_activations"


def tiny_setup(hidden_dim=8, n=48, seed=0):
    torch.manual_seed(seed)
    model = ShortcutCNN(hidden_dim=hidden_dim, num_classes=2)
    data = TensorDataset(torch.randn(n, 3, 28, 28), torch.randint(0, 2, (n,)), torch.randint(0, 4, (n,)))
    return model, DataLoader(data, batch_size=16, shuffle=False)


class LinearAlgebraTests(unittest.TestCase):
    def test_orthonormal_basis_keeps_order(self):
        torch.manual_seed(0)
        D = torch.randn(3, 8)
        Q = orthonormal_basis(D)
        self.assertEqual(tuple(Q.shape), (8, 3))
        self.assertTrue(torch.allclose(Q.T @ Q, torch.eye(3), atol=1e-5))
        cos = (Q[:, 0] @ D[0]) / D[0].norm()
        self.assertAlmostEqual(abs(cos.item()), 1.0, places=5)        # first column = first direction
        residual = D[1] - Q[:, :2] @ (Q[:, :2].T @ D[1])
        self.assertLess(residual.norm().item(), 1e-5)                 # first 2 columns span D[:2]

    def test_empty_directions_give_identity_edit(self):
        Q = orthonormal_basis(torch.zeros(0, 8))
        self.assertEqual(tuple(Q.shape), (8, 0))
        A, c = projection_edit(Q)
        self.assertTrue(torch.equal(A, torch.eye(8)))
        self.assertTrue(torch.equal(c, torch.zeros(8)))

    def test_projection_removes_span_and_keeps_rest(self):
        torch.manual_seed(1)
        Q = orthonormal_basis(torch.randn(2, 8))
        A, _ = projection_edit(Q)
        self.assertLess((A @ Q).abs().max().item(), 1e-5)
        v = torch.randn(8)
        v_perp = v - Q @ (Q.T @ v)
        self.assertTrue(torch.allclose(A @ v_perp, v_perp, atol=1e-5))

    def test_centered_projection_sets_removed_part_to_mean(self):
        torch.manual_seed(2)
        Q = orthonormal_basis(torch.randn(2, 8))
        mu = torch.randn(8)
        A, c = projection_edit(Q, mu)
        h = torch.randn(5, 8)
        edited = h @ A.T + c
        self.assertTrue(torch.allclose(edited @ Q, (mu @ Q).expand(5, 2), atol=1e-5))

    def test_fold_matches_editing_the_hidden_layer(self):
        model, _ = tiny_setup()
        torch.manual_seed(3)
        Q = orthonormal_basis(torch.randn(2, 8))
        A, c = projection_edit(Q, torch.rand(8))
        h = torch.rand(5, 8)
        with torch.no_grad():
            expected = model.classifier(h @ A.T + c)
            fold_affine_edit(model, A, c)
            actual = model.classifier(h)
        self.assertTrue(torch.allclose(actual, expected, atol=1e-5))

    def test_refit_bias_changes_only_the_bias(self):
        model, _ = tiny_setup()
        torch.manual_seed(5)
        acts = torch.rand(200, 8)
        y = (acts[:, 0] > 0.9).long()                                 # imbalanced labels: bias matters
        W0 = model.classifier.weight.detach().clone()
        b0 = model.classifier.bias.detach().clone()
        loss_before = F.cross_entropy(model.classifier(acts), y).item()
        refit_bias(model, acts, y)
        self.assertTrue(torch.equal(model.classifier.weight, W0))
        self.assertFalse(torch.equal(model.classifier.bias, b0))
        self.assertLess(F.cross_entropy(model.classifier(acts), y).item(), loss_before)


class DirectionFinderTests(unittest.TestCase):
    def test_registry(self):
        self.assertEqual(set(FINDERS), {"sae", "mistake_pca", "mean_diff", "random"})

    def test_mean_diff_is_unit_mistake_minus_correct(self):
        acts = torch.tensor([[2., 0., 0.], [4., 0., 0.], [0., 1., 0.], [0., 3., 0.]])
        mistakes = torch.tensor([True, True, False, False])
        with patch(PATCH, return_value=(acts, mistakes, None)):
            D = mean_diff_directions(None, [])
        expected = torch.tensor([3., -2., 0.]) / torch.tensor([3., -2., 0.]).norm()
        self.assertTrue(torch.allclose(D, expected.unsqueeze(0), atol=1e-6))

    def test_mean_diff_empty_without_mistakes(self):
        acts, mistakes = torch.rand(4, 3), torch.zeros(4, dtype=torch.bool)
        with patch(PATCH, return_value=(acts, mistakes, None)):
            self.assertEqual(tuple(mean_diff_directions(None, []).shape), (0, 3))

    def test_mistake_pca_finds_main_axis_of_mistakes(self):
        torch.manual_seed(6)
        n = 200
        acts = torch.zeros(n, 4)
        acts[:, 0] = 5 * torch.randn(n)                               # big variance on axis 0
        acts[:, 1] = 1 * torch.randn(n)                               # small variance on axis 1
        mistakes = torch.ones(n, dtype=torch.bool)
        mistakes[:10] = False
        with patch(PATCH, return_value=(acts, mistakes, None)):
            D = mistake_pca_directions(None, [], max_rank=2)
        self.assertEqual(tuple(D.shape), (2, 4))
        self.assertAlmostEqual(abs(D[0, 0].item()), 1.0, places=2)
        self.assertAlmostEqual(abs(D[1, 1].item()), 1.0, places=2)
        self.assertTrue(torch.allclose(D @ D.T, torch.eye(2), atol=1e-5))

    def test_sae_directions_keep_only_features_overactive_on_mistakes(self):
        sae = TopKSAE(input_dim=4, latent_dim=4, k=4)
        with torch.no_grad():
            sae.encoder.weight.copy_(torch.eye(4))
            sae.encoder.bias.zero_()
            sae.decoder.weight.copy_(torch.eye(4) * 2.0)              # norms get normalized away
        acts = torch.tensor([[1., 0., 3., 0.], [0., 2., 0., 0.]])    # diff = [1, -2, 3, 0]
        mistakes = torch.tensor([True, False])
        with patch(PATCH, return_value=(acts, mistakes, None)):
            D = sae_directions(None, [], sae=sae, max_rank=4, rule="contrast")
        expected = torch.tensor([[0., 0., 1., 0.], [1., 0., 0., 0.]])
        self.assertTrue(torch.allclose(D, expected))

    def test_random_directions_are_seeded_and_orthonormal(self):
        model, _ = tiny_setup()
        a = random_directions(model, max_rank=3, seed=0)
        b = random_directions(model, max_rank=3, seed=0)
        c = random_directions(model, max_rank=3, seed=1)
        self.assertTrue(torch.equal(a, b))
        self.assertFalse(torch.equal(a, c))
        self.assertTrue(torch.allclose(a @ a.T, torch.eye(3), atol=1e-5))


class RankStoppingTests(unittest.TestCase):
    def setUp(self):
        self.model, self.loader = tiny_setup()
        torch.manual_seed(7)
        self.D = torch.randn(3, 8)
        self.W0 = self.model.classifier.weight.detach().clone()
        self.b0 = self.model.classifier.bias.detach().clone()

    def test_rank_editor_never_stacks_edits(self):
        editor = RankEditor(self.model, self.D, self.loader)
        editor.set_rank(2)
        w2 = self.model.classifier.weight.detach().clone()
        editor.set_rank(2)
        self.assertTrue(torch.equal(self.model.classifier.weight, w2))
        editor.set_rank(0)
        self.assertTrue(torch.equal(self.model.classifier.weight, self.W0))
        self.assertTrue(torch.equal(self.model.classifier.bias, self.b0))

    def test_fixed_rule_walks_to_max_rank(self):
        res = project_with_stopping(self.model, self.D, self.loader, self.loader, "fixed")
        self.assertEqual(res["budget_used"], 3)
        self.assertEqual([t["k"] for t in res["extra"]["trajectory"]], [0, 1, 2, 3])
        self.assertEqual(res["meta"]["kind"], "track2_projection")
        self.assertFalse(res["meta"]["uses_group_labels"])
        self.assertEqual(res["meta"]["method_name"], "projection+fixed")
        json.dumps(res["extra"])

    def test_max_rank_caps_the_walk(self):
        res = project_with_stopping(self.model, self.D, self.loader, self.loader, "fixed", max_rank=1)
        self.assertEqual(len(res["extra"]["trajectory"]), 2)
        self.assertEqual(res["budget_used"], 1)

    def test_revert_to_zero_restores_original_classifier(self):
        res = project_with_stopping(self.model, self.D, self.loader, self.loader, lambda t: 0)
        self.assertEqual(res["budget_used"], 0)
        self.assertTrue(torch.equal(self.model.classifier.weight, self.W0))
        self.assertTrue(torch.equal(self.model.classifier.bias, self.b0))

    def test_recalibrate_changes_bias_not_weights(self):
        plain_model, loader = tiny_setup()
        recal_model, _ = tiny_setup()
        project_with_stopping(plain_model, self.D, loader, loader, "fixed", max_rank=2)
        project_with_stopping(recal_model, self.D, loader, loader, "fixed", max_rank=2, recalibrate=True)
        self.assertTrue(torch.allclose(plain_model.classifier.weight, recal_model.classifier.weight))
        self.assertFalse(torch.allclose(plain_model.classifier.bias, recal_model.classifier.bias))

    def test_shuffled_stop_loader_is_rejected(self):
        shuffled = DataLoader(self.loader.dataset, batch_size=16, shuffle=True)
        with self.assertRaises(ValueError):
            project_with_stopping(self.model, self.D, self.loader, shuffled, "fixed")



if __name__ == "__main__":
    unittest.main()
