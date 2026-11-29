import json
import unittest

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from sae_debias.core.stopping import (
    DEFAULT_TOL,
    cal_metrics,
    check_stopping_rule,
    split_cal_dataset,
)
from sae_debias.models.cnn import ShortcutCNN
from sae_debias.track1.stopping import (
    iterative_prune_with_stopping,
    prune_along_ranking,
    ranking_from_scores,
)


def traj(key, values):
    return [{"k": 4 * i, key: v} for i, v in enumerate(values)]


class Echo(nn.Module):
    """Returns its input as logits, so correctness is fully controlled by the data."""

    def forward(self, x):
        return x


def logits_for(preds, n_classes=2):
    return nn.functional.one_hot(torch.tensor(preds), n_classes).float() * 5.0


def tiny_cnn_setup(hidden_dim=8, n=32, seed=0):
    torch.manual_seed(seed)
    model = ShortcutCNN(hidden_dim=hidden_dim)
    data = TensorDataset(torch.randn(n, 3, 28, 28), torch.randint(0, 10, (n,)), torch.zeros(n, dtype=torch.long))
    return model, DataLoader(data, batch_size=8, shuffle=False)


def masked_neurons(model):
    if model.hidden_mask is None:
        return []
    return torch.nonzero(model.hidden_mask == 0).flatten().tolist()


class RuleTests(unittest.TestCase):
    def test_fixed_never_fires(self):
        t = traj("balanced_acc", [0.5, 0.1, 0.0, 0.0])
        for i in range(1, len(t) + 1):
            self.assertIsNone(check_stopping_rule(t[:i], "fixed"))

    def test_balanced_acc_plateau_reverts_to_best(self):
        t = traj("balanced_acc", [0.5, 0.6, 0.7, 0.69, 0.68])
        self.assertIsNone(check_stopping_rule(t[:4], "balanced_acc_plateau", patience=2))
        self.assertEqual(check_stopping_rule(t, "balanced_acc_plateau", patience=2), 2)

    def test_balanced_acc_plateau_ignores_gains_within_tol(self):
        t = traj("balanced_acc", [0.5, 0.502, 0.503])
        self.assertEqual(check_stopping_rule(t, "balanced_acc_plateau", tol=0.005, patience=2), 0)

    def test_loss_plateau(self):
        t = traj("loss", [0.5, 0.4, 0.41, 0.42])
        self.assertIsNone(check_stopping_rule(t[:3], "loss_plateau", patience=2))
        self.assertEqual(check_stopping_rule(t, "loss_plateau", patience=2), 1)

    def test_loss_plateau_stops_at_zero_when_loss_only_rises(self):
        t = traj("loss", [0.10, 0.12, 0.15])
        self.assertEqual(check_stopping_rule(t, "loss_plateau", patience=2), 0)

    def test_acc_drop_reverts_to_previous_step(self):
        t = traj("acc", [0.95, 0.948, 0.93])
        self.assertIsNone(check_stopping_rule(t[:2], "acc_drop", tol=0.01))
        self.assertEqual(check_stopping_rule(t, "acc_drop", tol=0.01), 1)

    def test_acc_drop_uses_per_rule_default_tol(self):
        self.assertEqual(DEFAULT_TOL["acc_drop"], 0.01)
        t = traj("acc", [0.95, 0.945])   # 0.5-point drop: under the default 1-point budget
        self.assertIsNone(check_stopping_rule(t, "acc_drop"))

    def test_custom_callable_rule(self):
        t = traj("acc", [0.9, 0.8])
        self.assertEqual(check_stopping_rule(t, lambda tr: 0), 0)

    def test_unknown_rule_raises(self):
        with self.assertRaises(ValueError):
            check_stopping_rule(traj("acc", [0.9, 0.8]), "nope")


class CalMetricsTests(unittest.TestCase):
    def test_balanced_acc_is_half_at_base(self):
        y = torch.tensor([0, 0, 1, 1])
        x = logits_for([0, 1, 1, 0])                      # right, wrong, right, wrong
        loader = DataLoader(TensorDataset(x, y, torch.zeros(4)), batch_size=2)
        m, correct = cal_metrics(Echo(), loader)
        self.assertEqual(correct.tolist(), [True, False, True, False])
        self.assertAlmostEqual(m["acc"], 0.5)
        self.assertAlmostEqual(m["right_acc"], 1.0)
        self.assertAlmostEqual(m["wrong_acc"], 0.0)
        self.assertAlmostEqual(m["balanced_acc"], 0.5)
        self.assertEqual((m["n_base_right"], m["n_base_wrong"]), (2, 2))

    def test_balanced_acc_against_base_slices(self):
        y = torch.tensor([0, 0, 1, 1])
        base_correct = torch.tensor([True, False, True, False])
        x = logits_for([0, 0, 0, 1])                      # base-right: 1/2 now, base-wrong: 2/2 now
        loader = DataLoader(TensorDataset(x, y, torch.zeros(4)), batch_size=4)
        m, _ = cal_metrics(Echo(), loader, base_correct=base_correct)
        self.assertAlmostEqual(m["right_acc"], 0.5)
        self.assertAlmostEqual(m["wrong_acc"], 1.0)
        self.assertAlmostEqual(m["balanced_acc"], 0.75)

    def test_no_base_mistakes_falls_back_and_is_json_safe(self):
        y = torch.tensor([0, 1])
        loader = DataLoader(TensorDataset(logits_for([0, 1]), y, torch.zeros(2)), batch_size=2)
        m, _ = cal_metrics(Echo(), loader)
        self.assertIsNone(m["wrong_acc"])
        self.assertAlmostEqual(m["balanced_acc"], 1.0)
        json.loads(json.dumps(m, allow_nan=False))

    def test_base_correct_length_mismatch_raises(self):
        loader = DataLoader(TensorDataset(logits_for([0, 1]), torch.tensor([0, 1]), torch.zeros(2)), batch_size=2)
        with self.assertRaises(ValueError):
            cal_metrics(Echo(), loader, base_correct=torch.tensor([True, True, True]))


class SplitTests(unittest.TestCase):
    def setUp(self):
        self.ds = TensorDataset(torch.arange(100).float(), torch.zeros(100, dtype=torch.long), torch.zeros(100))

    def _ids(self, loader):
        return torch.cat([b[0] for b in loader]).long().tolist()

    def test_disjoint_cover_and_unshuffled(self):
        score, stop = split_cal_dataset(self.ds, seed=0, batch_size=16)
        a, b = self._ids(score), self._ids(stop)
        self.assertEqual(len(a), 50)
        self.assertEqual(len(b), 50)
        self.assertTrue(set(a).isdisjoint(b))
        self.assertEqual(sorted(a + b), list(range(100)))
        self.assertEqual(b, self._ids(stop))                       # same order every pass

    def test_seed_controls_split(self):
        s0 = self._ids(split_cal_dataset(self.ds, seed=0)[1])
        self.assertEqual(s0, self._ids(split_cal_dataset(self.ds, seed=0)[1]))
        self.assertNotEqual(s0, self._ids(split_cal_dataset(self.ds, seed=1)[1]))

    def test_shuffled_stop_loader_is_rejected(self):
        model, loader = tiny_cnn_setup()
        shuffled = DataLoader(loader.dataset, batch_size=8, shuffle=True)
        with self.assertRaises(ValueError):
            prune_along_ranking(model, torch.zeros(8), shuffled, rule="fixed")


class PruneAlongRankingTests(unittest.TestCase):
    SCORES = torch.tensor([0.1, 5.0, 3.0, 0.0, 4.0, 2.0, 1.0, 0.5])   # ranking: 1,4,2,5,6,7,0,3

    def test_ranking_is_stable_on_ties(self):
        self.assertEqual(ranking_from_scores(torch.tensor([0.0, 2.0, 0.0, 1.0])), [1, 3, 0, 2])

    def test_fixed_masks_exactly_the_top_k(self):
        model, loader = tiny_cnn_setup()
        res = prune_along_ranking(model, self.SCORES, loader, rule="fixed", step_size=2, max_budget=6)
        self.assertEqual(sorted(masked_neurons(model)), [1, 2, 4, 5, 6, 7])
        self.assertEqual(res["extra"]["pruned_indices"], [1, 4, 2, 5, 6, 7])
        self.assertEqual([t["k"] for t in res["extra"]["trajectory"]], [0, 2, 4, 6])
        self.assertEqual(res["budget_used"], 6)
        self.assertEqual(res["meta"]["method_name"], "ranked_pruning+fixed")
        self.assertEqual(res["meta"]["kind"], "track1_pruning")
        self.assertFalse(res["meta"]["uses_group_labels"])
        json.dumps(res["extra"])

    def test_budget_not_multiple_of_step_still_reaches_max(self):
        model, loader = tiny_cnn_setup()
        res = prune_along_ranking(model, self.SCORES, loader, rule="fixed", step_size=4, max_budget=6)
        self.assertEqual([t["k"] for t in res["extra"]["trajectory"]], [0, 4, 6])

    def test_revert_to_zero_clears_mask(self):
        model, loader = tiny_cnn_setup()
        res = prune_along_ranking(model, self.SCORES, loader, rule=lambda t: 0, step_size=2, max_budget=6)
        self.assertIsNone(model.hidden_mask)
        self.assertEqual(res["budget_used"], 0)
        self.assertEqual(res["extra"]["pruned_indices"], [])
        self.assertTrue(res["extra"]["rule_fired"])

    def test_revert_to_middle_step(self):
        model, loader = tiny_cnn_setup()

        def stop_on_third(t):
            return 1 if len(t) == 3 else None

        res = prune_along_ranking(model, self.SCORES, loader, rule=stop_on_third, step_size=2, max_budget=6)
        self.assertEqual(res["budget_used"], 2)
        self.assertEqual(sorted(masked_neurons(model)), [1, 4])
        self.assertEqual(len(res["extra"]["trajectory"]), 3)

    def test_scores_length_must_match_hidden_dim(self):
        model, loader = tiny_cnn_setup()
        with self.assertRaises(ValueError):
            prune_along_ranking(model, torch.zeros(5), loader, rule="fixed")


class IterativeTests(unittest.TestCase):
    def test_rescores_each_step_and_never_repicks(self):
        model, loader = tiny_cnn_setup()
        calls = []

        def constant_scorer(m, l, device="cpu", **kw):
            calls.append(None if m.hidden_mask is None else masked_neurons(m))
            return PruneAlongRankingTests.SCORES.clone()

        res = iterative_prune_with_stopping(model, loader, loader, rule="fixed", scorer_fn=constant_scorer,
                                            step_size=2, max_budget=6)
        self.assertEqual(res["extra"]["pruned_indices"], [1, 4, 2, 5, 6, 7])
        self.assertEqual(sorted(masked_neurons(model)), [1, 2, 4, 5, 6, 7])
        self.assertEqual(len(calls), 3)
        self.assertEqual(calls[0], None)                    # first score on the unmasked model
        self.assertEqual(sorted(calls[1]), [1, 4])          # later scores see the current mask

    def test_iterative_revert_to_zero_clears_mask(self):
        model, loader = tiny_cnn_setup()
        res = iterative_prune_with_stopping(model, loader, loader, rule=lambda t: 0,
                                            scorer_fn=lambda m, l, d="cpu", **kw: PruneAlongRankingTests.SCORES.clone(),
                                            step_size=2, max_budget=6)
        self.assertIsNone(model.hidden_mask)
        self.assertEqual(res["budget_used"], 0)

    def test_default_scorer_runs_end_to_end(self):
        model, loader = tiny_cnn_setup()
        res = iterative_prune_with_stopping(model, loader, loader, rule="balanced_acc_plateau",
                                            step_size=2, max_budget=4)
        self.assertEqual(len(masked_neurons(model)), res["budget_used"])
        self.assertEqual(res["meta"]["method_name"], "iterative_mistake_gradient+balanced_acc_plateau")


if __name__ == "__main__":
    unittest.main()
