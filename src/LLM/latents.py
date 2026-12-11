"""Label-free latent selection: can a score that reads no gender labels find the gender latents?

The labeled SAE oracle (methods.py) showed that zeroing the 2 most gender-separating latents at layer 22
gives most of LEACE's gain. On Neuronpedia (same Gemma Scope variant, average L0 72) they are
3497 (she / her / herself) and 1208 (he / his / him). Here latents are ranked by scores that read only
class labels and the ERM probe, and we ask:
  1. Where do the labeled top-2 gender latents rank under each score?  (diagnostic: reads gender labels)
  2. Ablate each score's top-k latents (k = 0..64), keep the ERM probe, choose k without labels: does
     worst-group accuracy improve, compared with removing random latents?
This is the language-model version of Track 1 (delete units) with SAE latents as the units.

Label-free scores, on the score half. v_j = W_dec[j] . w_raw is how far one unit of latent j moves the
ERM logit; g_i = p(class 1 | x_i) - y_i is dL/dlogit; z_ij is the mean-pooled code.
    attribution    Phase 1 rule: sum over score-half MISTAKES of z_ij g_i v_j, the first-order drop in
                   the mistake loss from zeroing latent j (attribution patching, Marks et al. 2025)
    decision       mean_i z_ij |v_j|: how much the probe leans on latent j on average
    against_label  sum_i max(0, -s_i z_ij v_j) with s_i = +1 for class 1, -1 for class 0: total push
                   toward the WRONG class over all score-half examples, mistakes or not
    random         random order among the latents active on the score half (control)
    decision_balanced  the decision ranking split by direction (pushes toward class 1 / class 0) and
                   interleaved, so latents are removed in pairs; added after the surgeon/psychologist
                   check (see PREREGISTRATION.md). Rule `one_pair`: remove exactly the top pair (k = 2).
    labeled        reference: the gender-separation ranking of methods.gender_latent_ranking (gender labels)

k is chosen on the stop half without group or gender labels (Phase 1's rules):
    acc_drop   largest k whose stop-half accuracy stays within 1 point of the unedited probe's
    bal_acc    k with the best balanced accuracy over the probe's right / wrong stop-half examples
The labeled reference instead picks k by the true stop-half WGA (as the sae_gender_oracle row does).
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np

from LLM.data import Splits
from LLM.methods import Config, Probe, _sigmoid, ablate_latents, evaluate, fit_probe, gender_latent_ranking

SCORES = ("attribution", "decision", "against_label", "random")
KS = (0, 1, 2, 4, 8, 16, 32, 64)
ACC_DROP_TOL = 0.01


def latent_scores(Z: np.ndarray, H: np.ndarray, y: np.ndarray, probe: Probe, W_dec: np.ndarray,
                  rng: np.random.RandomState) -> Dict[str, np.ndarray]:
    """Label-free scores per latent (higher = remove first). Reads class labels and the ERM probe."""
    v = (W_dec.astype(np.float64) @ probe.raw_direction())                  # [m]
    g = _sigmoid(probe.logit(H)) - y                                          # dL/dlogit
    mis = probe.predict(H) != y
    Z = Z.astype(np.float64)
    s = np.where(y == 1, 1.0, -1.0)
    active = Z.max(0) > 0
    rand = rng.rand(Z.shape[1])
    rand[~active] = -np.inf
    return {
        "attribution": (Z[mis] * g[mis, None]).sum(0) * v,
        "decision": Z.mean(0) * np.abs(v),
        "against_label": np.maximum(0.0, -(s[:, None] * Z) * v[None, :]).sum(0),
        "random": rand,
    }


def balanced_order(score: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Interleave the two directions: latents pushing toward class 1 (v > 0) and toward class 0
    (v < 0), each side ranked by `score`, so removal goes in pairs (one per class). Added after the
    surgeon/psychologist check, where removing she/her without he/his made the probe lopsided."""
    order = np.argsort(-score, kind="stable")
    pos, neg = order[v[order] > 0], order[v[order] < 0]
    n = min(len(pos), len(neg))
    paired = np.empty(2 * n, dtype=np.int64)
    paired[0::2], paired[1::2] = pos[:n], neg[:n]
    rest = np.concatenate([pos[n:], neg[n:], order[v[order] == 0]])
    return np.concatenate([paired, rest])


def _bal_acc(correct: np.ndarray, base_correct: np.ndarray) -> float:
    parts = [correct[base_correct].mean() if base_correct.any() else None,
             correct[~base_correct].mean() if (~base_correct).any() else None]
    parts = [p for p in parts if p is not None]
    return float(np.mean(parts))


def run_latent_check(feats: Dict[str, np.ndarray], W_dec: np.ndarray, y_all: np.ndarray, a_all: np.ndarray,
                     splits: Splits, cfg: Config, seed: int, group_names=None) -> dict:
    from LLM.data import GROUP_NAMES
    names_ = tuple(group_names or GROUP_NAMES)
    rng = np.random.RandomState(seed + 7000)
    names = ("train", "score", "stop", "test")
    idx = {s: getattr(splits, s) for s in names}
    H = {s: np.asarray(feats["resid"][idx[s]], dtype=np.float64) for s in names}
    Z = {s: np.asarray(feats["codes_mean"][idx[s]], dtype=np.float32) for s in names}
    y = {s: y_all[idx[s]] for s in names}
    a = {s: a_all[idx[s]] for s in names}

    erm = fit_probe(H["train"], y["train"], C=cfg.erm_c)
    erm_test = evaluate(erm.predict(H["test"]), y["test"], a["test"], names_)
    base_stop_correct = erm.predict(H["stop"]) == y["stop"]
    base_stop_acc = float(base_stop_correct.mean())

    labeled, _ = gender_latent_ranking(np.concatenate([Z["train"], Z["score"]]),
                                       np.concatenate([y["train"], y["score"]]),
                                       np.concatenate([a["train"], a["score"]]))
    gender_top = [int(j) for j in labeled[:2]]
    scores = latent_scores(Z["score"], H["score"], y["score"], erm, W_dec, rng)
    orders = {name: np.argsort(-sc, kind="stable") for name, sc in scores.items()}
    orders["decision_balanced"] = balanced_order(scores["decision"], W_dec.astype(np.float64) @ erm.raw_direction())
    orders["labeled"] = labeled

    out = {"seed": seed, "erm": erm_test, "gender_top": [int(j) for j in labeled[:10]], "ranks": {},
           "overlap16": {}, "top10": {}, "sweeps": {}, "chosen": {}}
    for name, order in orders.items():
        pos = np.empty(len(order), dtype=np.int64)
        pos[order] = np.arange(len(order))
        out["ranks"][name] = [int(pos[j]) + 1 for j in gender_top]               # 1 = top
        out["overlap16"][name] = len(set(order[:16].tolist()) & set(labeled[:16].tolist()))
        out["top10"][name] = [int(j) for j in order[:10]]
        sweep: List[dict] = []
        for k in KS:
            lat = order[:k]
            stop_pred = erm.predict(ablate_latents(H["stop"], Z["stop"], W_dec, lat))
            stop_correct = stop_pred == y["stop"]
            test = evaluate(erm.predict(ablate_latents(H["test"], Z["test"], W_dec, lat)), y["test"], a["test"], names_)
            sweep.append({"k": k, "stop_acc": float(stop_correct.mean()),
                          "stop_bal_acc": _bal_acc(stop_correct, base_stop_correct),
                          "stop_wga": evaluate(stop_pred, y["stop"], a["stop"], names_)["wga"],
                          "test_acc": test["acc"], "test_wga": test["wga"],
                          "test_conflicting_acc": test["conflicting_acc"]})
        out["sweeps"][name] = sweep
        if name == "labeled":
            rules = {"true_stop_wga": max(sweep, key=lambda r: (r["stop_wga"], -r["k"]))}
        else:
            # balanced removal only makes sense in whole pairs (even k)
            cand = [r for r in sweep if r["k"] % 2 == 0] if name == "decision_balanced" else sweep
            ok = [r for r in cand if r["stop_acc"] >= base_stop_acc - ACC_DROP_TOL]
            rules = {"acc_drop": max(ok, key=lambda r: r["k"]),
                     "bal_acc": max(cand, key=lambda r: (r["stop_bal_acc"], -r["k"]))}
            if name in ("decision_balanced", "random"):
                rules["one_pair"] = next(r for r in sweep if r["k"] == 2)
        out["chosen"][name] = {rule: {"k": r["k"], "test_acc": r["test_acc"], "test_wga": r["test_wga"]}
                               for rule, r in rules.items()}
    return out


def write_latent_summary(results: List[dict], path, layer: int, concept: str = "gender",
                         title: str = "") -> None:
    from sae_debias.core.protocol import paired_bootstrap_ci

    def ms(xs, f=100.0):
        xs = np.asarray(xs, dtype=float)
        return f"{f * xs.mean():.1f} ± {f * xs.std():.1f}" if len(xs) > 1 else f"{f * xs[0]:.1f}"

    erm_wga = np.array([r["erm"]["wga"] for r in results])
    names = list(results[0]["ranks"])
    lines = [f"# Label-free latent selection, {title or f'layer {layer}'} ({len(results)} seeds)", "",
             f"Can a score that reads no {concept} labels find the SAE's {concept} latents, and does removing its "
             "top-k latents (ERM probe kept) raise worst-group accuracy? See src/LLM/latents.py.", "",
             f"Labeled top-2 {concept} latents per seed: {[r['gender_top'][:2] for r in results]}.", "",
             f"## 1. Where do the labeled top-2 {concept} latents rank? (1 = removed first)", "",
             f"| score | rank of {concept} latent 1 (per seed) | rank of {concept} latent 2 (per seed) | "
             "overlap with labeled top-16 |", "|---|---|---|---|"]
    for n in names:
        r1 = [r["ranks"][n][0] for r in results]
        r2 = [r["ranks"][n][1] for r in results]
        lines.append(f"| {n} | median {int(np.median(r1))} {r1} | median {int(np.median(r2))} {r2} | "
                     f"{ms([r['overlap16'][n] for r in results], 1.0)} |")
    lines += ["", "## 2. Test WGA % after removing each score's top-k latents (sweep; reference only)", "",
              "| score | " + " | ".join(f"k={k}" for k in KS) + " |", "|---|" + "---|" * len(KS)]
    for n in names:
        lines.append(f"| {n} | " + " | ".join(ms([r["sweeps"][n][i]["test_wga"] for r in results])
                                              for i in range(len(KS))) + " |")
    lines += ["", "## 3. k chosen on the stop half (label-free rules; the labeled row reads true groups)", "",
              "| score | rule | k per seed | acc % | WGA % | ΔWGA vs ERM [95% CI] |", "|---|---|---|---|---|---|",
              f"| erm | – | 0 | {ms([r['erm']['acc'] for r in results])} | {ms(erm_wga)} | – |"]
    for n in names:
        for rule in results[0]["chosen"][n]:
            ch = [r["chosen"][n][rule] for r in results]
            w = np.array([c["test_wga"] for c in ch])
            ci = "n/a"
            if len(results) > 1:
                d, lo, hi = paired_bootstrap_ci(w, erm_wga)
                ci = f"{100 * d:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]" + ("*" if lo > 0 or hi < 0 else "")
            lines.append(f"| {n} | {rule} | {[c['k'] for c in ch]} | {ms([c['test_acc'] for c in ch])} | "
                         f"{ms(w)} | {ci} |")
    lines += ["", f"Top-10 latents per score (seed {results[0]['seed']}):", ""]
    lines += [f"- {n}: {results[0]['top10'][n]}" for n in names]
    lines.append("")
    path.write_text("\n".join(lines))
