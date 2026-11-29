import csv
import json
import tempfile
import unittest
from pathlib import Path

from sae_debias.core.device import pick_device
from sae_debias.phase1.cli import _parse_seeds
from sae_debias.phase1.summarize import summarize


def groups(a, b, c, d):
    return {"0": a, "1": b, "2": c, "3": d}


def env(name="GPU-A"):
    return {"device_name": name, "torch": "2.x"}


def data(fp):
    # 2x2 fixture: groups = 2 * label + attribute (n_attr = 2); the summary is generic over n_attr
    return {"dataset": "colored_mnist", "n_attr": 2, "train_corr": 0.98, "severity": 4, "noise_std": 0.0,
            "cal_size": 10000, "fingerprint": fp}


def stop_run(seed, wga_shift=0.0, machine="GPU-A", fp=None):
    base = {"overall_acc": 0.66, "wga": 0.58 + wga_shift, "group_accs": groups(0.99, 0.66, 0.58 + wga_shift, 0.99)}
    res = lambda m, rule, w, k: {"method": m, "rule": rule, "stopped_k": k, "rule_fired": True,
                                 "overall_acc": 0.6, "wga": w, "group_accs": groups(0.99, w + 0.05, w, 0.99)}
    return {"seed": seed, "env": env(machine), "data": data(fp or f"fp{seed}"), "baseline": base,
            "methods": [{"method": m, "oracle_k": 0, "oracle_wga": base["wga"],
                         "test_sweep": [{"k": k, "wga": base["wga"] - 0.01 * k} for k in (0, 8, 16, 32, 64)]}
                        for m in ("sae_guided", "random")],
            "results": [res("sae_guided", "loss_plateau", 0.40 + wga_shift, 8),
                        res("random", "loss_plateau", 0.55 + wga_shift, 4)]}


def track2_run(seed, machine="GPU-A", fp=None):
    base = {"overall_acc": 0.66, "wga": 0.58, "group_accs": groups(0.99, 0.66, 0.58, 0.99)}
    row = lambda m, rule, w, fam, sup, rank=0: {"method": m, "rule": rule, "rank": rank, "family": fam,
                                                "supervision": sup, "overall_acc": 0.8, "wga": w,
                                                "group_accs": groups(0.98, w + 0.02, w, 0.98)}
    return {"seed": seed, "env": env(machine), "data": data(fp or f"fp{seed}"), "baseline": base,
            "settings": {"center": False, "recalibrate": True, "max_rank": 2},
            "methods": [{"method": m, "oracle_rank": 1, "oracle_wga": 0.8,
                         "test_sweep": [{"rank": r, "wga": 0.58 + 0.1 * r} for r in range(3)]}
                        for m in ("mistake_pca", "random")]
                       + [{"method": "dfr", "family": "track2_baseline"}],
            "results": [row("mistake_pca", "acc_drop", 0.80 + 0.01 * seed, "track2_method", "label_free", 2),
                        row("random", "acc_drop", 0.60, "track2_method", "control", 1),
                        row("dfr", "group_labeled_wga", 0.90, "track2_baseline", "group_labels_reference")]}


def jtt_run(seed):
    return {"seed": seed, "env": env(), "data": data(f"fp{seed}"),
            "results": [{"method": "jtt", "rule": "group_labeled_wga", "family": "all_tracks_reference",
                         "supervision": "group_labels_reference", "overall_acc": 0.85, "wga": 0.82,
                         "group_accs": groups(0.9, 0.85, 0.82, 0.9)}]}


def write(root: Path, name: str, obj: dict):
    root.mkdir(parents=True, exist_ok=True)
    (root / name).write_text(json.dumps(obj), encoding="utf-8")


class SummarizeTests(unittest.TestCase):
    def build(self, tmp: Path, **kw):
        for s in (0, 1, 2):
            write(tmp / "track1", f"stop_seed{s}.json", stop_run(s, wga_shift=0.01 * s, **kw))
            write(tmp / "track2", f"track2_seed{s}_recal.json", track2_run(s, **kw))
            write(tmp / "baselines", f"jtt_seed{s}.json", jtt_run(s))

    def test_report_sections_csv_and_ci(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            self.build(tmp)
            report = summarize(str(tmp))
            for heading in ("## 0. Consistency checks", "## 1. Unedited ERM model", "## 2. Track 1",
                            "## 3.1 Track 2", "How to read"):
                self.assertIn(heading, report)
            self.assertIn("All checks passed.", report)
            self.assertEqual(report.count("| all_tracks_reference |"), 2)    # JTT in both tracks
            self.assertIn("track2_baseline", report)
            self.assertIn("group_labels_reference", report)
            self.assertIn(" * |", report)                                   # a CI that excludes 0
            self.assertTrue((tmp / "summary.md").exists())
            with open(tmp / "summary_rows.csv", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 3 * 2 + 3 * 3)                      # track1 rows + track2 rows
            self.assertEqual({r["track"] for r in rows}, {"track1", "track2 (plain + bias refit)"})

    def test_warns_on_mixed_machines_and_data(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            self.build(tmp)
            write(tmp / "track2", "track2_seed0_recal.json", track2_run(0, machine="GPU-B", fp="other"))
            report = summarize(str(tmp))
            self.assertIn("more than one machine", report)
            self.assertIn("Different data for the same seed", report)

    def test_warns_on_duplicate_seeds(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            self.build(tmp)
            write(tmp / "other_machine", "stop_seed0.json", stop_run(0))
            self.assertIn("the same seed appears in several files", summarize(str(tmp)))

    def test_empty_dir_raises(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(FileNotFoundError):
                summarize(d)


class CliHelperTests(unittest.TestCase):
    def test_parse_seeds(self):
        self.assertEqual(_parse_seeds("0-7"), list(range(8)))
        self.assertEqual(_parse_seeds("0,2,5"), [0, 2, 5])
        self.assertEqual(_parse_seeds("1-2,6"), [1, 2, 6])

    def test_sweep_dispatches_and_skips_existing(self):
        from unittest.mock import patch

        import sae_debias.phase1.cli as cli
        calls = []
        with tempfile.TemporaryDirectory() as d:
            write(Path(d) / "track1", "stop_seed1.json", {})               # already done -> skipped
            with patch.object(cli, "stop", lambda **kw: calls.append(("stop", kw["seed"], kw["out_dir"]))), \
                 patch.object(cli, "track2", lambda **kw: calls.append(("track2", kw["seed"], kw["recalibrate"]))), \
                 patch.object(cli, "jtt_cmd", lambda **kw: calls.append(("jtt", kw["seed"], kw["device"]))):
                cli.sweep(seeds="0-1", commands="stop,track2,jtt", out_dir=d, device="cpu")
        self.assertEqual(calls, [("stop", 0, str(Path(d) / "track1")),
                                 ("track2", 0, True), ("track2", 1, True),
                                 ("jtt", 0, "cpu"), ("jtt", 1, "cpu")])

    def test_pick_device(self):
        self.assertEqual(pick_device("cpu"), "cpu")
        self.assertIn(pick_device("auto"), ("cuda", "mps", "cpu"))
        with self.assertRaises(ValueError):
            pick_device("tpu")


if __name__ == "__main__":
    unittest.main()
