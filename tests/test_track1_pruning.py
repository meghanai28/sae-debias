import unittest
from unittest.mock import patch

import torch

from sae_debias.models.cnn import ShortcutCNN
from sae_debias.track1.pruning import sae_guided_pruning
from sae_debias.models.sae import TopKSAE


class SAEPruningTest(unittest.TestCase):
    def test_mask_follows_score_order(self):
        model = ShortcutCNN(hidden_dim=4)
        sae = TopKSAE(input_dim=4, latent_dim=4, k=4)
        with torch.no_grad():
            sae.encoder.weight.copy_(torch.eye(4))
            sae.encoder.bias.zero_()
            sae.decoder.weight.copy_(torch.eye(4))

        # With identity weights the neuron scores equal the code contrast.
        activations = torch.tensor([[1., 4., 2., 8.], [0., 0., 0., 0.]])
        mistakes = torch.tensor([True, False])
        with patch("sae_debias.track1.pruning.collect_calibration",
                   return_value=(activations, mistakes, None)):
            result = sae_guided_pruning(model, [], budget=2, sae=sae, rule="contrast")

        self.assertEqual(model.hidden_mask.tolist(), [1., 0., 1., 0.])
        self.assertEqual(result["extra"]["pruned_indices"], [3, 1])
