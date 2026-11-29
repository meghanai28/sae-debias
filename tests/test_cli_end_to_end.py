"""End-to-end check of every Phase 1 command on a tiny synthetic dataset (CPU, ~1 minute).

Patches the MNIST loader with a small fake dataset that has the same interface, then runs
`stop`, `track2` (all methods and baselines), `jtt`, `sweep` and `summarize` exactly as a
real run would. Catches wiring errors before a long GPU run; the numbers mean nothing.
"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch.utils.data import Dataset, Subset

import sae_debias.phase1.cli as cli
from sae_debias.phase1.summarize import summarize


class FakeColoredMNIST(Dataset):
    """Same attributes as datasets.colored_mnist.ColoredMNIST: images, labels, groups."""

    def __init__(self, n, seed, corr):
        g = torch.Generator().manual_seed(seed)
        y = torch.randint(0, 2, (n,), generator=g)
        color = torch.where(torch.rand(n, generator=g) < corr, y, 1 - y)
        img = 0.1 * torch.rand(n, 3, 28, 28, generator=g)
        img[color == 0, 0] += 0.8                                  # red / blue channel = color cue
        img[color == 1, 2] += 0.8
        img[:, :, 10:18, 10:18] += 0.5 * y.view(-1, 1, 1, 1).float()   # "shape" cue
        self.images, self.labels, self.groups = img, y, 2 * y + color

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return self.images[i], self.labels[i], self.groups[i]


def fake_load(data_dir, seed, cal_size=10_000, train_corr=0.98, noise_std=0.3, **kw):
    full = FakeColoredMNIST(500, seed, 0.8)
    test = FakeColoredMNIST(200, seed + 1000, 0.1)
    perm = torch.randperm(500, generator=torch.Generator().manual_seed(seed + 2000)).tolist()
    return Subset(full, perm[200:]), Subset(full, perm[:200]), test


TINY = dict(epochs=1, sae_epochs=1, sae_latent_dim=64, sae_k=8, device="cpu")


class EndToEndTests(unittest.TestCase):
    def test_all_commands_then_summarize(self):
        with tempfile.TemporaryDirectory() as d, patch.object(cli, "load_colored_mnist", fake_load):
            out = Path(d)
            cli.stop(seed=0, out_dir=str(out / "track1"), max_budget=16, **TINY)
            cli.track2(seed=0, recalibrate=True, out_dir=str(out / "track2"), max_rank=3, **TINY)
            cli.jtt_cmd(seed=0, out_dir=str(out / "baselines"), t_grid="1", up_weights="2", epochs=1, device="cpu")

            stop = json.loads((out / "track1" / "stop_seed0.json").read_text())
            t2 = json.loads((out / "track2" / "track2_seed0_recal.json").read_text())
            jtt = json.loads((out / "baselines" / "jtt_seed0.json").read_text())

            for rec in (stop, t2, jtt):
                self.assertEqual(rec["env"]["device"], "cpu")
                self.assertTrue(rec["data"]["fingerprint"])
            self.assertEqual(stop["sae_info"]["recipe"], "topk_auxk")
            self.assertIn("alive_latents", stop["sae_info"]["health"])
            self.assertEqual(stop["data"]["fingerprint"], t2["data"]["fingerprint"])   # same data, same seed
            self.assertEqual(stop["baseline"]["per_example_correct"],                  # same ERM model
                             t2["baseline"]["per_example_correct"])
            methods = {r["method"] for r in t2["results"]}
            self.assertEqual(methods, set(cli.TRACK2_ALL))
            self.assertEqual({r["family"] for r in t2["results"]}, {"track2_method", "track2_baseline"})

            report = summarize(str(out))
            for heading in ("## 0. Consistency checks", "SAE health", "## 2. Track 1", "## 3.1 Track 2"):
                self.assertIn(heading, report)
            self.assertIn("All checks passed.", report)
            self.assertTrue((out / "summary_rows.csv").exists())

    def test_sweep_skips_finished_seed(self):
        with tempfile.TemporaryDirectory() as d, patch.object(cli, "load_colored_mnist", fake_load):
            (Path(d) / "baselines").mkdir()
            (Path(d) / "baselines" / "jtt_seed0.json").write_text("{}")
            calls = []
            with patch.object(cli, "jtt_cmd", lambda **kw: calls.append(kw["seed"])):
                cli.sweep(seeds="0-1", commands="jtt", out_dir=d, device="cpu")
            self.assertEqual(calls, [1])


if __name__ == "__main__":
    unittest.main()
