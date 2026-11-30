"""Phase 2 Track 2 (`phase2.cli track2` / `jtt`) on a tiny fake MNIST (CPU, about a minute).

Patches torchvision's MNIST with small random "digits" so the real Multi-Shortcut MNIST builder,
the cached ERM, every Track 2 method / baseline and JTT run exactly as on real data. Catches
wiring errors before a long run; the numbers mean nothing.
"""

import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from typer.testing import CliRunner

import sae_debias.phase2.cli as p2
from sae_debias.baselines.track2.leace import leace_edit_matrix, residualize_by_class
from sae_debias.datasets import multicue_mnist as mc


def _fake_mnist(n, seed):
    g = torch.Generator().manual_seed(seed)
    targets = torch.arange(n) % 10
    data = (torch.rand(n, 28, 28, generator=g) * 60).to(torch.uint8)
    for d in range(10):                                   # weak "shape" signal per digit
        data[targets == d, 2 * d + 2:2 * d + 4, 6:22] = 200
    return SimpleNamespace(data=data, targets=targets)


@pytest.fixture(scope="module")
def workdir(tmp_path_factory):
    root = tmp_path_factory.mktemp("phase2")
    fakes = {True: _fake_mnist(11_000, 0), False: _fake_mnist(1_500, 1)}   # cal_size is 10k
    with patch.object(mc.datasets, "MNIST", lambda root, train, download: fakes[train]):
        yield root


TINY = ["--epochs", "1", "--sae-epochs", "1", "--sae-latent-dim", "64", "--sae-k", "4", "--device", "cpu"]


def _run(workdir, *args):
    res = CliRunner().invoke(p2.app, [*args, "--data-dir", str(workdir / "data"), "--out-dir", str(workdir / "runs")])
    assert res.exit_code == 0, res.output + repr(res.exception)
    return res.output


# 1. Concept matrix: one one-hot block per cue type; clean images are all zeros.
def test_cue_concept_matrix():
    info = {"slices": torch.tensor([0, 1, 2, 1, 5]), "cue_values": torch.tensor([-1, 3, 7, 0, 9]),
            "cue_names": mc.CUE_NAMES}
    Z = p2.cue_concept_matrix(info)
    assert Z.shape == (5, 50)
    assert Z[0].sum() == 0                                         # clean
    assert Z[1, 3] == 1 and Z[2, 17] == 1 and Z[3, 0] == 1 and Z[4, 49] == 1
    assert (Z.sum(1) == torch.tensor([0., 1, 1, 1, 1])).all()
    Zt = p2.cue_concept_matrix(info, ["patch"])                    # one cue type only
    assert Zt.shape == (5, 10) and Zt[2, 7] == 1 and Zt.sum() == 1


# 2. LEACE with a concept matrix leaves no linear covariance between the edited features and Z.
def test_leace_matrix_erases_linear_info():
    g = torch.Generator().manual_seed(0)
    Z = torch.zeros(2000, 6)
    Z[torch.arange(2000), torch.randint(0, 6, (2000,), generator=g)] = 1
    X = torch.randn(2000, 16, generator=g) + Z @ torch.randn(6, 16, generator=g) * 3
    A, c = leace_edit_matrix(X, Z)
    Xe = X @ A.T + c
    cov = (Xe - Xe.mean(0)).T @ (Z - Z.mean(0)) / len(X)
    assert cov.abs().max() < 1e-3


# 2b. Class-conditional LEACE (residualized on the label) removes the within-class cue information
#     and keeps the label decodable when the cue agrees with the label 98% of the time.
def test_residualized_leace_keeps_label():
    g = torch.Generator().manual_seed(0)
    n, d = 5000, 32
    y = torch.randint(0, 10, (n,), generator=g)
    cue = torch.where(torch.rand(n, generator=g) < 0.98, y, torch.randint(0, 10, (n,), generator=g))
    Y, Z = torch.nn.functional.one_hot(y, 10).double(), torch.nn.functional.one_hot(cue, 10).double()
    X = (Y @ torch.randn(10, d, generator=g, dtype=torch.float64) * 2
         + Z @ torch.randn(10, d, generator=g, dtype=torch.float64) * 2
         + torch.randn(n, d, generator=g, dtype=torch.float64))

    def label_acc(Xe):
        Xb = torch.cat([Xe, torch.ones(n, 1, dtype=Xe.dtype)], 1)
        W = torch.linalg.lstsq(Xb, Y).solution
        return ((Xb @ W).argmax(1) == y).double().mean().item()

    Zr = residualize_by_class(Z, y)
    A_res, c_res = leace_edit_matrix(X, Zr)
    X_res = X @ A_res.T.double() + c_res.double()
    assert label_acc(X_res) > 0.95                                        # class-conditional keeps it
    cov = (X_res - X_res.mean(0)).T @ (Zr - Zr.mean(0)) / n               # within-class cue info gone
    assert cov.abs().max() < 1e-3


# 3. track2 runs every method and baseline, logs the per-cue readout, and skips finished seeds.
def test_track2_end_to_end(workdir):
    out = _run(workdir, "track2", "--seeds", "0", "--max-rank", "2", *TINY)
    assert "Saved" in out
    path = next((workdir / "runs").rglob("track2/track2_seed0_recal.json"))
    rec = json.loads(path.read_text())
    methods = {r["method"] for r in rec["results"]}
    assert set(p2.TRACK2_ALL) <= methods
    assert {f"leace@{c}" for c in mc.CUE_NAMES} <= methods
    for r in rec["results"]:
        assert set(r["cue_gaps"]) == set(mc.CUE_NAMES) and "clean_acc" in r and "wga" in r
    sweeps = [s for s in rec["methods"] if "test_sweep" in s]
    assert {s["method"] for s in sweeps} == set(p2.TRACK2_METHODS)
    assert all("cue_gaps" in row for s in sweeps for row in s["test_sweep"])
    assert rec["erm"]["data_fingerprint"] == rec["data"]["fingerprint"]   # reused the cached ERM data
    assert "skipping" in _run(workdir, "track2", "--seeds", "0", "--max-rank", "2", *TINY)
    leace = [s for s in rec["methods"] if s["method"].startswith("leace")]
    assert all(s["n_fit"] == rec["split_sizes"]["score"] and s["residualize_on_labels"] for s in leace)


# 3b. --tag writes a separate log, so rerunning a subset never overwrites the full run.
def test_track2_tag(workdir):
    _run(workdir, "track2", "--seeds", "0", "--methods", "leace_oracle", "--tag", "leacefix", *TINY)
    tagged = next((workdir / "runs").rglob("track2/track2_seed0_recal_leacefix.json"))
    rec = json.loads(tagged.read_text())
    assert {r["method"] for r in rec["results"]} == {"leace_oracle"} | {f"leace@{c}" for c in mc.CUE_NAMES}
    full = json.loads(next((workdir / "runs").rglob("track2/track2_seed0_recal.json")).read_text())
    assert "sae" in {r["method"] for r in full["results"]}                # full run untouched


# 4. JTT runs with the per-cue readout.
def test_jtt_end_to_end(workdir):
    _run(workdir, "jtt", "--seeds", "0", "--t-grid", "1", "--up-weights", "20", "--epochs", "1", "--device", "cpu")
    rec = json.loads(next((workdir / "runs").rglob("baselines/jtt_seed0.json")).read_text())
    r = rec["results"][0]
    assert r["method"] == "jtt" and set(r["cue_gaps"]) == set(mc.CUE_NAMES)
