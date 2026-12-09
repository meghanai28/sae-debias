"""Label-free pseudo-groups (core.groups) and DFR on inferred groups (track2.dfr_inferred)."""

import json
import unittest

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from sae_debias.baselines._head import worst_group_acc
from sae_debias.core.groups import (
    NONE,
    fit_group_inferer,
    grouping_quality,
    infer_groups,
    true_conflict_from_groups,
)
from sae_debias.models.sae import TopKSAE
from sae_debias.track2.dfr_inferred import balanced_sample, dfr_inferred

from tests.test_baselines import FIT, STOP, TEST, Stub, loader, wga_on

TRUE_CONFLICT = true_conflict_from_groups(2)       # toy groups: 2 * y + s, conflicting when s != y


def toy_sae() -> TopKSAE:
    """4 features: relu(x1), relu(-x1) (spurious sign), relu(x0), relu(-x0) (core sign)."""
    sae = TopKSAE(input_dim=2, latent_dim=4, k=4)
    with torch.no_grad():
        sae.encoder.weight.copy_(torch.tensor([[0.0, 1.0], [0.0, -1.0], [1.0, 0.0], [-1.0, 0.0]]))
        sae.encoder.bias.zero_()
        sae.decoder.weight.copy_(sae.encoder.weight.T)
    return sae


def with_groups(ds, g):
    X, y, _ = ds.tensors
    return TensorDataset(X, y, g)


class GroupInferenceTests(unittest.TestCase):
    def test_knn_outliers_find_conflicting_examples(self):
        model, sae = Stub(), toy_sae()
        inf = fit_group_inferer(model, loader(FIT), n_classes=2, source="sae_knn", sae=sae, mad_k=3)
        self.assertEqual(len(inf.thresholds), 2)
        _, _, g, pg, conf = infer_groups(model, inf, loader(STOP), sae=sae)
        q = grouping_quality(conf, TRUE_CONFLICT(g))
        self.assertGreater(q["recall"], 0.8)
        self.assertGreater(q["precision"], 3 * q["base_rate"])         # toy data: noisy core feature
        self.assertTrue(((pg // 2) == STOP.tensors[1]).all())

    def test_knn_excludes_self_on_fit_split(self):
        model, sae = Stub(), toy_sae()
        inf = fit_group_inferer(model, loader(FIT), n_classes=2, source="sae_knn", sae=sae, knn=1)
        X, y, _ = FIT.tensors
        self.assertGreater(inf.outlier_scores(sae, X, y).max().item(), 0.0)   # self-match would give all 0

    def test_sae_groups_find_the_spurious_feature(self):
        model, sae = Stub(), toy_sae()
        inf = fit_group_inferer(model, loader(FIT), n_classes=2, source="sae", sae=sae)
        self.assertTrue(set(inf.harmful_latents) <= {0, 1} and inf.harmful_latents)   # spurious features
        owner = dict(zip(inf.harmful_latents, inf.owners))
        self.assertTrue(all(owner[f] == {0: 1, 1: 0}[f] for f in owner))   # relu(x1) -> class 1, relu(-x1) -> 0
        _, _, g, pg, conf = infer_groups(model, inf, loader(STOP), sae=sae)
        q = grouping_quality(conf, TRUE_CONFLICT(g))
        self.assertGreater(q["f1"], 0.8)
        self.assertTrue(((pg // 2) == STOP.tensors[1]).all())            # pseudo-group keeps the class

    def test_error_groups_are_erm_mistakes(self):
        model = Stub()
        inf = fit_group_inferer(model, loader(FIT), n_classes=2, source="erm_errors")
        X, y, _ = STOP.tensors
        _, _, _, _, conf = infer_groups(model, inf, loader(STOP))
        with torch.no_grad():
            self.assertTrue((conf == (model(X).argmax(-1) != y)).all())

    def test_never_reads_true_groups(self):
        """Scrambling the true group labels must not change the inferred split."""
        model, sae = Stub(), toy_sae()
        scrambled = with_groups(FIT, torch.randint(0, 4, (len(FIT),), generator=torch.Generator().manual_seed(0)))
        a = fit_group_inferer(model, loader(FIT), n_classes=2, source="sae", sae=sae)
        b = fit_group_inferer(model, loader(scrambled), n_classes=2, source="sae", sae=sae)
        self.assertEqual((a.harmful_latents, a.owners), (b.harmful_latents, b.owners))
        a = fit_group_inferer(model, loader(FIT), n_classes=2, source="sae_knn", sae=sae)
        b = fit_group_inferer(model, loader(scrambled), n_classes=2, source="sae_knn", sae=sae)
        self.assertEqual(a.thresholds, b.thresholds)

    def test_no_harmful_feature_means_aligned(self):
        sae = toy_sae()
        inf = fit_group_inferer(Stub(), loader(FIT), n_classes=2, source="sae", sae=sae)
        inf.harmful_latents, inf.owners = [], []
        self.assertTrue((inf.votes(sae, FIT.tensors[0]) == NONE).all())
        _, _, _, _, conf = infer_groups(Stub(), inf, loader(FIT), sae=sae)
        self.assertFalse(conf.any())

    def test_oracle_source_reads_true_split(self):
        inf = fit_group_inferer(Stub(), loader(FIT), n_classes=2, source="oracle", true_conflict=TRUE_CONFLICT)
        _, _, g, _, conf = infer_groups(Stub(), inf, loader(STOP))
        self.assertTrue((conf == TRUE_CONFLICT(g)).all())

    def test_balanced_sample_modes(self):
        groups = np.array([0] * 90 + [1] * 10)
        up = balanced_sample(groups, np.random.RandomState(0), "upsample")
        self.assertEqual(np.bincount(groups[up]).tolist(), [50, 50])
        down = balanced_sample(groups, np.random.RandomState(0), "subsample")
        self.assertEqual(np.bincount(groups[down]).tolist(), [10, 10])

    def test_quality_metrics(self):
        q = grouping_quality(torch.tensor([1, 1, 0, 0]), torch.tensor([1, 0, 1, 0]))
        self.assertEqual((q["precision"], q["recall"], q["accuracy"]), (0.5, 0.5, 0.5))


class DfrInferredTests(unittest.TestCase):
    def test_label_free_dfr_recovers_core_feature(self):
        for source, balance in (("sae_knn", "upsample"), ("sae", "upsample"), ("sae", "subsample"),
                                ("erm_errors", "upsample"), ("oracle", "upsample")):
            with self.subTest(source=source, balance=balance):
                model = Stub()
                before = wga_on(model, TEST)
                res = dfr_inferred(model, loader(FIT), loader(STOP), loader(FIT), n_classes=2, source=source,
                                   balance=balance, mad_k=3, sae=toy_sae(), true_conflict=TRUE_CONFLICT, num_retrains=5)
                self.assertGreater(wga_on(model, TEST), before + 0.2)
                meta = res["meta"]
                self.assertEqual(meta["uses_group_labels"], source == "oracle")
                self.assertTrue(meta["refits_head"] and not meta["modifies_backbone"])
                self.assertIn("grouping_quality", res["extra"])
                json.dumps(res["extra"])

    def test_result_does_not_depend_on_true_groups(self):
        """Same head with real or scrambled group labels (they only feed the logged diagnostic)."""
        gen = torch.Generator().manual_seed(1)
        heads = []
        for fit, stop in ((FIT, STOP), (with_groups(FIT, torch.randint(0, 4, (len(FIT),), generator=gen)),
                                        with_groups(STOP, torch.randint(0, 4, (len(STOP),), generator=gen)))):
            model = Stub()
            dfr_inferred(model, loader(fit), loader(stop), loader(fit), n_classes=2, sae=toy_sae(), num_retrains=3)
            heads.append(model.classifier.weight.detach().clone())
        # liblinear shuffles internally without a seed (as in the official DFR code), so two runs on the
        # SAME data already differ by ~1e-4; a leak of the true groups would change the head far more.
        self.assertTrue(torch.allclose(*heads, atol=1e-2))


if __name__ == "__main__":
    unittest.main()
