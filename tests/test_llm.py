"""LLM pilot (src/LLM): data splits, the Gemma extraction plumbing on a tiny random Gemma 2, and every
method on synthetic features with a planted gender shortcut. No downloads; CPU only."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from LLM.data import Pool, build_pool, seed_splits
from LLM.gemma import JumpReLUSAE, extract
from LLM.methods import (Config, ablate_latents, group_balanced_weights, run_seed, soft_group_accs)
from LLM.summary import write_summary


def fake_bias_in_bios(n_train=(400, 300, 60, 200), n_test=(80, 70, 30, 60)):
    """DatasetDict with the HF columns; cells in order male prof, female prof, male nurse, female nurse."""
    from datasets import Dataset, DatasetDict
    cells = ((21, 0), (21, 1), (13, 0), (13, 1))

    def split(ns):
        prof, gen, txt = [], [], []
        for (p, g), n in zip(cells, ns):
            prof += [p] * n
            gen += [g] * n
            txt += [f"bio {p} {g} {i}" for i in range(n)]
        prof += [5] * 20                      # another profession, must be ignored
        gen += [0] * 20
        txt += ["other"] * 20
        return Dataset.from_dict({"hard_text": txt, "profession": prof, "gender": gen})

    return DatasetDict({"train": split(n_train), "test": split(n_test)})


class DataTests(unittest.TestCase):
    def test_pool_and_splits(self):
        pool = build_pool(pool_aligned=200, pool_conflicting=40, test_per_cell=100, dataset=fake_bias_in_bios())
        c = pool.counts()
        self.assertEqual(c["train_pool"], {"male professor": 200, "female professor": 40,
                                           "male nurse": 40, "female nurse": 200})
        self.assertEqual(set(c["test"].values()), {30})          # balanced, limited by the smallest cell
        for i in range(len(pool)):                                # texts line up with labels
            _, p, g, _ = pool.texts[i].split()
            self.assertEqual((int(p) == 13, int(g)), (bool(pool.y[i]), int(pool.a[i])))
        s = seed_splits(pool, seed=0, n_train=100, n_cal=60, train_corr=0.9)
        parts = [set(s.train), set(s.score), set(s.stop)]
        self.assertFalse(parts[0] & parts[1] or parts[0] & parts[2] or parts[1] & parts[2])
        self.assertEqual(len(s.train), 200)
        self.assertEqual(int((pool.y[s.train] != pool.a[s.train]).sum()), 20)   # exactly 10% per class
        self.assertEqual(len(s.score) + len(s.stop), 120)
        self.assertTrue((pool.part[s.test] == 1).all())
        s2 = seed_splits(pool, seed=0, n_train=100, n_cal=60, train_corr=0.9)
        self.assertTrue(np.array_equal(s.train, s2.train))
        with self.assertRaises(ValueError):
            seed_splits(pool, seed=0, n_train=150, n_cal=100, train_corr=0.9)


class FakeTokenizer:
    bos_token_id, pad_token_id = 2, 0

    def __call__(self, texts, truncation=True, max_length=None):
        ids = [[2] + [3 + (ord(ch) % 60) for ch in t] for t in texts]
        return {"input_ids": [x[:max_length] for x in ids] if truncation and max_length else ids}


def tiny_gemma():
    from transformers import Gemma2Config, Gemma2Model
    cfg = Gemma2Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
                       num_attention_heads=2, num_key_value_heads=1, head_dim=16, max_position_embeddings=128,
                       sliding_window=4, pad_token_id=0, bos_token_id=2)
    cfg._attn_implementation = "eager"
    torch.manual_seed(0)
    return Gemma2Model(cfg).eval()


def random_sae(d=32, m=48, seed=0):
    g = torch.Generator().manual_seed(seed)
    return JumpReLUSAE(torch.randn(d, m, generator=g) * 0.3, torch.randn(m, d, generator=g) * 0.3,
                       torch.zeros(m), torch.zeros(d), torch.full((m,), 0.1))


class ExtractTests(unittest.TestCase):
    def test_pooling_resume_and_order(self):
        base, tok = tiny_gemma(), FakeTokenizer()
        texts = ["a", "hello there", "xyz" * 5, "bb", "the quick brown fox", "q" * 30, "mid size", "z"]
        saes = {1: random_sae(seed=1), 2: random_sae(seed=2)}
        calls = []
        base.register_forward_pre_hook(lambda *args: calls.append(1))
        with tempfile.TemporaryDirectory() as tmp:
            extract(texts, base, tok, saes, tmp, batch_size=3, max_tokens=12, chunk_size=3, log=lambda m: None)
            self.assertEqual(len(calls), 3)                     # 3 chunks of at most 3 texts, batch 3
            resid = np.load(Path(tmp) / "resid_L1.npy")
            cm = np.load(Path(tmp) / "codes_mean_L2.npy")
            cx = np.load(Path(tmp) / "codes_max_L2.npy")
            self.assertEqual(resid.shape, (8, 32))
            self.assertEqual(cm.shape, (8, 48))
            for i in (1, 4, 5):            # each text alone: mean over tokens after BOS, no padding
                ids = torch.tensor([tok([texts[i]], max_length=12)["input_ids"][0]])
                cap = {}
                hooks = [base.layers[L].register_forward_hook(
                    lambda mod, inp, out, L=L: cap.__setitem__(L, out)) for L in (1, 2)]
                with torch.no_grad():
                    base(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
                for h in hooks:
                    h.remove()
                np.testing.assert_allclose(resid[i], cap[1][0, 1:].mean(0).numpy(), atol=1e-4)
                f = saes[2].encode(cap[2][0, 1:])
                np.testing.assert_allclose(cm[i], f.mean(0).numpy(), atol=2e-3, rtol=1e-2)
                np.testing.assert_allclose(cx[i], f.max(0).values.numpy(), atol=2e-3, rtol=1e-2)
            health = json.loads((Path(tmp) / "health.json").read_text())
            self.assertTrue(np.isfinite(health["layer_1"]["fve"]))
            # finished cache: nothing reruns; lost final arrays: rebuilt from chunks without the model
            n_calls = len(calls)
            extract(texts, base, tok, saes, tmp, batch_size=3, max_tokens=12, chunk_size=3, log=lambda m: None)
            (Path(tmp) / "health.json").unlink()
            (Path(tmp) / "resid_L1.npy").unlink()
            extract(texts, base, tok, saes, tmp, batch_size=3, max_tokens=12, chunk_size=3, log=lambda m: None)
            self.assertEqual(len(calls), n_calls)
            np.testing.assert_allclose(np.load(Path(tmp) / "resid_L1.npy"), resid)


    @unittest.skipUnless(torch.backends.mps.is_available(), "needs an Apple GPU")
    def test_mps_matches_cpu(self):
        """The real run uses the Apple GPU (MPS), which has no float64."""
        texts = ["a", "hello there", "xyz" * 5, "the quick brown fox", "q" * 30]
        out = {}
        for device in ("cpu", "mps"):
            with tempfile.TemporaryDirectory() as tmp:
                extract(texts, tiny_gemma().to(device), FakeTokenizer(), {1: random_sae(seed=1)}, tmp,
                        batch_size=2, max_tokens=12, chunk_size=4, device=device, log=lambda m: None)
                out[device] = (np.load(Path(tmp) / "resid_L1.npy"), np.load(Path(tmp) / "codes_mean_L1.npy"),
                               json.loads((Path(tmp) / "health.json").read_text())["layer_1"]["fve"])
        np.testing.assert_allclose(out["mps"][0], out["cpu"][0], atol=1e-3)
        np.testing.assert_allclose(out["mps"][1].astype(np.float32), out["cpu"][1].astype(np.float32), atol=5e-3)
        self.assertAlmostEqual(out["mps"][2], out["cpu"][2], places=3)


def synthetic(seed=0, d=16, m=24):
    """Pool with a planted shortcut: gender is a strong, clean signal (latents 0/1), profession weak."""
    rng = np.random.RandomState(seed)
    Q, _ = np.linalg.qr(rng.randn(d, d))
    u, v = Q[:, 0], Q[:, 1]                                # profession, gender directions
    W_dec = rng.randn(m, d) * 0.3
    W_dec[0], W_dec[1] = 1.0 * v, -1.0 * v                 # latent 0 = female, latent 1 = male
    W_dec[4:] -= np.outer(W_dec[4:] @ v, v)                # other latents carry no gender
    cells = {(0, 0): 300, (0, 1): 40, (1, 0): 40, (1, 1): 300}
    ys, As, parts = [], [], []
    for part, sizes in ((0, cells), (1, {k: 100 for k in cells})):
        for (y, a), n in sizes.items():
            ys += [y] * n
            As += [a] * n
            parts += [part] * n
    y, a = np.array(ys), np.array(As)
    n = len(y)
    Z = np.zeros((n, m), dtype=np.float32)
    Z[:, 0] = 2.0 * (a == 1)
    Z[:, 1] = 2.0 * (a == 0)
    noise_lat = rng.rand(n, m - 4) < 0.2
    Z[:, 4:] = noise_lat * rng.rand(n, m - 4)
    H = Z @ W_dec + np.outer(np.where(y == 1, 0.35, -0.35), u) + 0.5 * rng.randn(n, d)
    pool = Pool(texts=[], y=y, a=a, part=np.array(parts), hf_row=np.arange(n))
    feats = {"resid": H.astype(np.float32), "codes_mean": Z, "codes_max": Z}
    return pool, feats, W_dec.astype(np.float32)


class MethodTests(unittest.TestCase):
    def test_weights_and_ablation(self):
        y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        q = np.array([1, 0, 0, 0, 1, 1, 0, 0], dtype=float)
        w = group_balanced_weights(y, q)
        for c in (0, 1):
            for mem in (q, 1 - q):
                self.assertAlmostEqual(float((w * mem)[y == c].sum()), len(y) / 4)
        self.assertEqual(soft_group_accs(np.array([1, 1, 0, 0, 1, 0, 1, 1], bool), y, q),
                         [1.0, 1 / 3, 0.5, 1.0])
        H, Z, W = np.ones((2, 3)), np.array([[1.0, 2.0], [0.0, 1.0]]), np.array([[1.0, 0, 0], [0, 1.0, 0]])
        np.testing.assert_allclose(ablate_latents(H, Z, W, [1]), [[1, -1, 1], [1, 0, 1]])

    def test_run_seed_on_planted_shortcut(self):
        pool, feats, W_dec = synthetic()
        splits = seed_splits(pool, seed=0, n_train=150, n_cal=100, train_corr=0.9)
        res = run_seed(feats, W_dec, pool.y, pool.a, splits, Config(), seed=0, log=lambda m: None)
        rows = {r["method"]: r for r in res["rows"]}
        for r in rows.values():
            self.assertTrue(np.isfinite(r["acc"]) and np.isfinite(r["wga"]), r["method"])
        for name in ("erm", "dfr[sae_knn]", "dfr[sae_gmm_dw|soft]", "dfr[oracle]", "leace[sae_knn]",
                     "leace[oracle]", "leace_gender", "sae_gender_oracle|retrain", "dfr[raw_knn|select=true]"):
            self.assertIn(name, rows)
        erm = rows["erm"]
        self.assertGreater(erm["gap"], 0.2)                              # the shortcut is real
        self.assertGreater(rows["dfr[oracle]"]["wga"], erm["wga"] + 0.1)
        self.assertGreater(rows["leace_gender"]["wga"], erm["wga"] + 0.1)
        self.assertGreater(rows["leace[oracle]"]["wga"], erm["wga"] + 0.1)
        self.assertIn(rows["sae_gender_oracle"]["extra"]["top_latents"][0]["latent"], (0, 1))
        self.assertGreater(rows["sae_gender_oracle"]["wga"], erm["wga"] + 0.1)
        q = res["grouping_quality"]["oracle"]["stop"]
        self.assertEqual((q["precision"], q["recall"]), (1.0, 1.0))
        self.assertEqual(rows["dfr[oracle]"]["supervision"], "group_labels")
        self.assertEqual(rows["leace[sae_knn]"]["supervision"], "label_free")

    def test_latent_check(self):
        from LLM.latents import KS, run_latent_check, write_latent_summary
        pool, feats, W_dec = synthetic()
        splits = seed_splits(pool, seed=0, n_train=150, n_cal=100, train_corr=0.9)
        res = run_latent_check(feats, W_dec, pool.y, pool.a, splits, Config(), seed=0)
        self.assertEqual(set(res["gender_top"][:2]), {0, 1})                  # the planted gender latents
        self.assertEqual(sorted(res["ranks"]["labeled"]), [1, 2])
        for name in ("attribution", "decision", "against_label", "random", "labeled"):
            self.assertEqual([r["k"] for r in res["sweeps"][name]], list(KS))
            self.assertEqual(res["sweeps"][name][0]["test_wga"], res["erm"]["wga"])   # k = 0 is no edit
        self.assertEqual(sorted(res["ranks"]["decision"]), [1, 2])            # the probe leans on gender
        self.assertGreater(res["chosen"]["labeled"]["true_stop_wga"]["test_wga"], res["erm"]["wga"] + 0.1)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "latents.md"
            write_latent_summary([res], path, layer=22)
            self.assertIn("## 3.", path.read_text())

    def test_balanced_order(self):
        from LLM.latents import balanced_order
        order = balanced_order(np.array([5.0, 4, 3, 2, 1]), np.array([1.0, 1, -1, 1, -1]))
        self.assertEqual(order.tolist(), [0, 2, 1, 4, 3])        # pairs (class 1, class 0), then the rest

    def test_phase1_color_ranking_and_metrics(self):
        from LLM.phase1_latents import _metrics, color_latent_ranking
        rng = np.random.RandomState(0)
        digit, color = rng.randint(0, 10, 2000), rng.randint(0, 10, 2000)
        g = 10 * digit + color
        Z = rng.rand(2000, 30) * 0.1
        Z[:, 7] += color == 3                          # a "color 3" latent, independent of digit
        Z[:, 12] += digit == 5                         # a digit latent: no color signal within a digit
        order = color_latent_ranking(Z, g)
        self.assertEqual(order[0], 7)
        self.assertGreater(list(order).index(12), 10)
        m = _metrics(digit.copy(), g)                  # perfect predictions
        self.assertEqual((m["acc"], m["wga"], m["matched_acc"], m["mismatched_acc"]), (1.0, 1.0, 1.0, 1.0))

    def test_summary(self):
        pool, feats, W_dec = synthetic()
        with tempfile.TemporaryDirectory() as tmp:
            cfg = {"layer": 22, "n_train": 150, "n_cal": 100, "train_corr": 0.9, "group_codes": "mean",
                   "sae": {"repo": "x", "layer": 22, "width": "16k", "average_l0": 72},
                   "health": {"fve": 0.8, "mean_l0": 70.0}, "pool_fingerprint": "abc"}
            for seed in (0, 1):
                splits = seed_splits(pool, seed=seed, n_train=150, n_cal=100, train_corr=0.9)
                res = run_seed(feats, W_dec, pool.y, pool.a, splits, Config(), seed=seed, log=lambda m: None)
                (Path(tmp) / f"seed{seed}.json").write_text(json.dumps({"seed": seed, "config": cfg, **res}))
            text = write_summary(tmp).read_text()
            for heading in ("## 1.", "## 2.", "## 3.", "## 4.", "## 5.", "## 6.", "## 7."):
                self.assertIn(heading, text)
            self.assertTrue((Path(tmp) / "rows.csv").exists())


if __name__ == "__main__":
    unittest.main()
