import unittest

import torch

from sae_debias.models.sae import TopKSAE, sae_health, train_topk_sae


def relu_acts(n=3000, d=64, seed=0):
    g = torch.Generator().manual_seed(seed)
    basis = torch.randn(12, d, generator=g)
    return torch.relu(torch.randn(n, 12, generator=g) @ basis + 0.1 * torch.randn(n, d, generator=g))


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
