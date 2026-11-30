import unittest

import torch

from sae_debias.models.sae import TopKSAE, sae_health, train_topk_sae


def relu_acts(n=3000, d=64, seed=0):
    g = torch.Generator().manual_seed(seed)
    basis = torch.randn(12, d, generator=g)
    return torch.relu(torch.randn(n, 12, generator=g) @ basis + 0.1 * torch.randn(n, d, generator=g))


class _TwoFeatureModel(torch.nn.Module):
    """hidden = input (2 features: core, spurious); classifier reads mostly the spurious feature."""

    def __init__(self):
        super().__init__()
        self.classifier = torch.nn.Linear(2, 2)
        with torch.no_grad():
            self.classifier.weight.copy_(torch.tensor([[-0.5, -3.0], [0.5, 3.0]]))
            self.classifier.bias.zero_()

    def forward_hidden(self, x):
        return x


def _toy_loader(n=2000, corr=0.9, seed=0):
    from torch.utils.data import DataLoader, TensorDataset
    g = torch.Generator().manual_seed(seed)
    y = torch.randint(0, 2, (n,), generator=g)
    s = torch.where(torch.rand(n, generator=g) < corr, y, 1 - y)
    core = y.float() + 0.1 * torch.rand(n, generator=g)       # non-negative, like post-ReLU activations
    spur = s.float() + 0.1 * torch.rand(n, generator=g)
    x = torch.stack([core, spur], 1) - 0.5
    return DataLoader(TensorDataset(x, y, 2 * y + s), batch_size=256)


class AttributionTests(unittest.TestCase):
    def setUp(self):
        self.sae = TopKSAE(input_dim=2, latent_dim=2, k=2)
        with torch.no_grad():
            self.sae.encoder.weight.copy_(torch.eye(2))
            self.sae.encoder.bias.fill_(1.0)                     # keep both codes positive
            self.sae.decoder.weight.copy_(torch.eye(2))

    def test_spurious_feature_is_harmful_core_is_helpful(self):
        from sae_debias.models.sae import sae_feature_attribution
        scores = sae_feature_attribution(_TwoFeatureModel(), self.sae, _toy_loader())
        self.assertGreater(scores[1].item(), 0.0)                # removing spurious lowers mistake loss
        self.assertLess(scores[0].item(), 0.0)                   # removing core would raise it

    def test_neuron_routing_sums_to_harmful_attribution(self):
        from sae_debias.models.sae import sae_feature_attribution
        scores, route = sae_feature_attribution(_TwoFeatureModel(), self.sae, _toy_loader(),
                                                return_neuron_routing=True)
        self.assertAlmostEqual(route.sum().item(), scores.clamp(min=0).sum().item(), places=3)
        self.assertGreater(route[1].item(), route[0].item())     # identity SAE: harm flows through neuron 1

    def test_scorers_accept_both_rules(self):
        from sae_debias.track1.pruning import sae_neuron_scores
        from sae_debias.track2.directions import sae_directions
        model, loader = _TwoFeatureModel(), _toy_loader()
        for rule in ("attribution", "contrast"):
            self.assertEqual(tuple(sae_neuron_scores(model, loader, sae=self.sae, rule=rule).shape), (2,))
        D = sae_directions(model, loader, sae=self.sae, max_rank=2, rule="attribution")
        self.assertTrue(torch.allclose(D, torch.tensor([[0.0, 1.0]])))    # only the spurious feature
        with self.assertRaises(ValueError):
            sae_neuron_scores(model, loader, sae=self.sae, rule="nope")


class SAETests(unittest.TestCase):
    def test_recipes_and_health(self):
        acts = relu_acts()
        basic, b_info = train_topk_sae(acts, latent_dim=256, k=8, epochs=3, recipe="basic")
        auxk, a_info = train_topk_sae(acts, latent_dim=256, k=8, epochs=3, recipe="topk_auxk")
        self.assertIsNone(basic.b_pre)                                     # original architecture
        self.assertIsNotNone(auxk.b_pre)
        self.assertTrue(torch.allclose(auxk.decoder.weight.norm(dim=0), torch.ones(256), atol=1e-5))
        for info in (b_info, a_info):
            self.assertEqual(set(info["health"]), {"fve", "alive_latents", "dead_latents", "dead_fraction"})
            self.assertEqual(info["n_train_activations"], len(acts))
        self.assertGreater(a_info["health"]["alive_latents"], b_info["health"]["alive_latents"])
        self.assertIn("dead_latents", a_info["history"][-1])

    def test_topk_sparsity_and_reconstruction_shapes(self):
        sae = TopKSAE(input_dim=16, latent_dim=64, k=4, pre_bias=True)
        x = torch.rand(10, 16)
        recon, z = sae(x)
        self.assertEqual(tuple(recon.shape), (10, 16))
        self.assertTrue(((z > 0).sum(1) <= 4).all())

    def test_health_counts_dead_latents(self):
        sae = TopKSAE(input_dim=4, latent_dim=4, k=4)
        with torch.no_grad():
            sae.encoder.weight.copy_(torch.eye(4))
            sae.encoder.bias.copy_(torch.tensor([0.0, 0.0, -100.0, -100.0]))   # latents 2, 3 never fire
            sae.decoder.weight.copy_(torch.eye(4))
        h = sae_health(sae, torch.rand(50, 4))
        self.assertEqual((h["alive_latents"], h["dead_latents"]), (2, 2))

    def test_unknown_recipe_raises(self):
        with self.assertRaises(ValueError):
            train_topk_sae(relu_acts(n=100), recipe="nope")


if __name__ == "__main__":
    unittest.main()
