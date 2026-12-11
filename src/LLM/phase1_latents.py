"""The decision score on Phase 1 (Colored MNIST): does the label-free latent selection that found the
gender latents in Gemma also find color in our CNN's SAE?

Same setup as `phase1.cli` (`_setup`: ERM ShortcutCNN, Top-k SAE on the 128-d hidden layer, the
score / stop halves of calibration) and the same scores and rules as latents.py, adapted to 10
classes. v_j = W_cls d_j in R^10 is how one unit of latent j moves each class logit.
    decision       mean_i z_ij * std_c(v_j): how much the classifier leans on latent j on average
                   (with 2 classes this is mean z |v|: the logit difference is one number)
    attribution    Phase 1's rule as is (models.sae.sae_feature_attribution on score-half mistakes)
    against_label  sum_i z_ij * max(0, max_{c != y_i} v_jc - v_j,y_i): push toward a wrong class
    random         control
    labeled        reference: latents ranked by how much their mean code differs across COLORS within
                   each digit (eta^2; reads color labels), on the training set + score half
Edit: zero the top-k latents in the hidden layer, h <- h - z_S W_dec[S] (SAE error kept), classifier
unchanged. k by acc_drop / bal_acc on the stop half (label-free). The labeled row picks k by the true
stop-half balanced accuracy (mean of matched and mismatched accuracy): stop-half WGA over 100 cells
is degenerate, since most mismatched cells hold 0-2 images.
Test metrics: accuracy, WGA over the 100 (digit, color) cells, matched and mismatched accuracy.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np
import torch

from LLM.latents import ACC_DROP_TOL, KS, _bal_acc

REPO = Path(__file__).resolve().parents[2]
N_ATTR = 10


def _metrics(pred: np.ndarray, g: np.ndarray) -> dict:
    y, color = g // N_ATTR, g % N_ATTR
    correct = pred == y
    matched = y == color
    return {"acc": float(correct.mean()),
            "wga": float(min(correct[g == k].mean() for k in np.unique(g))),
            "matched_acc": float(correct[matched].mean()),
            "mismatched_acc": float(correct[~matched].mean())}


def color_latent_ranking(Z: np.ndarray, g: np.ndarray) -> np.ndarray:
    """Within each digit, the share of a latent's variance explained by color (eta^2), summed over
    digits. Reads color labels."""
    y, color = g // N_ATTR, g % N_ATTR
    score = np.zeros(Z.shape[1])
    for c in np.unique(y):
        Zc, col = Z[y == c], color[y == c]
        mu = Zc.mean(0)
        total = ((Zc - mu) ** 2).sum(0) + 1e-9
        between = sum((col == k).sum() * (Zc[col == k].mean(0) - mu) ** 2 for k in np.unique(col))
        score += between / total
    return np.argsort(-score, kind="stable")


def run_phase1_seed(seed: int, *, device: str = "auto", epochs: int = 20, sae_epochs: int = 30,
                    data_dir: str = str(REPO / "data")) -> dict:
    from sae_debias.core.stopping import split_cal_dataset
    from sae_debias.models.cnn import hidden_activations
    from sae_debias.models.sae import sae_feature_attribution
    from sae_debias.phase1.cli import _setup
    from torch.utils.data import DataLoader

    ctx = _setup(seed, epochs, 1e-3, 512, 16, sae_epochs, 0.98, 0.0, 10_000, data_dir, device=device)
    model, sae, dev = ctx.model.eval(), ctx.sae.eval(), ctx.device
    score_loader, stop_loader = split_cal_dataset(ctx.cal_set, seed)
    loaders = {"train": DataLoader(ctx.train_set, batch_size=512, shuffle=False), "score": score_loader,
               "stop": stop_loader, "test": ctx.test_loader}
    H, Z, g = {}, {}, {}
    with torch.no_grad():
        for s, loader in loaders.items():
            acts, _, groups = hidden_activations(model, loader, dev)
            H[s] = acts.numpy().astype(np.float64)
            Z[s] = torch.cat([sae.encode(c.to(dev)).cpu() for c in torch.split(acts, 4096)]).numpy().astype(np.float64)
            g[s] = groups.numpy()
    y = {s: g[s] // N_ATTR for s in g}
    D = sae.decoder.weight.detach().cpu().numpy().T.astype(np.float64)        # [latents, hidden], unit rows
    W = model.classifier.weight.detach().cpu().numpy().astype(np.float64)    # [classes, hidden]
    b = model.classifier.bias.detach().cpu().numpy().astype(np.float64)
    V = D @ W.T                                                                # [latents, classes]

    def predict(Hs):
        return (Hs @ W.T + b).argmax(1)

    def ablate(s, lat):
        lat = np.asarray(lat, dtype=np.int64)
        return H[s] - Z[s][:, lat] @ D[lat] if len(lat) else H[s]

    # label-free scores on the score half
    Zs, ys = Z["score"], y["score"]
    top2 = np.argsort(-V, axis=1)[:, :2]
    best_other = np.where(top2[:, :1] == ys[None, :], V[np.arange(len(V)), top2[:, 1]][:, None],
                          V[np.arange(len(V)), top2[:, 0]][:, None])                    # [latents, n]
    rng = np.random.RandomState(seed + 7000)
    rand = rng.rand(Z["score"].shape[1])
    rand[Zs.max(0) <= 0] = -np.inf
    scores = {
        "attribution": sae_feature_attribution(model, sae, score_loader, dev).numpy(),
        "decision": Zs.mean(0) * V.std(1),
        "against_label": (Zs.T * np.maximum(0.0, best_other - V[:, ys])).sum(1),
        "random": rand,
    }
    orders: Dict[str, np.ndarray] = {n: np.argsort(-sc, kind="stable") for n, sc in scores.items()}
    orders["labeled"] = color_latent_ranking(np.concatenate([Z["train"], Z["score"]]),
                                             np.concatenate([g["train"], g["score"]]))
    labeled = orders["labeled"]

    erm_test = _metrics(predict(H["test"]), g["test"])
    base_stop_correct = predict(H["stop"]) == y["stop"]
    base_stop_acc = float(base_stop_correct.mean())
    out = {"seed": seed, "erm": erm_test, "gender_top": [int(j) for j in labeled[:10]], "ranks": {},
           "overlap16": {}, "top10": {}, "sweeps": {}, "chosen": {},
           "sae_health": ctx.sae_info["health"], "environment": ctx.env}
    for name, order in orders.items():
        pos = np.empty(len(order), dtype=np.int64)
        pos[order] = np.arange(len(order))
        out["ranks"][name] = [int(pos[j]) + 1 for j in labeled[:2]]
        out["overlap16"][name] = len(set(order[:16].tolist()) & set(labeled[:16].tolist()))
        out["top10"][name] = [int(j) for j in order[:10]]
        sweep = []
        for k in KS:
            stop_pred = predict(ablate("stop", order[:k]))
            stop_correct = stop_pred == y["stop"]
            sm = _metrics(stop_pred, g["stop"])
            test = _metrics(predict(ablate("test", order[:k])), g["test"])
            sweep.append({"k": k, "stop_acc": float(stop_correct.mean()),
                          "stop_bal_acc": _bal_acc(stop_correct, base_stop_correct),
                          "stop_true_balanced": 0.5 * (sm["matched_acc"] + sm["mismatched_acc"]),
                          "test_acc": test["acc"], "test_wga": test["wga"],
                          "test_mismatched_acc": test["mismatched_acc"], "test_matched_acc": test["matched_acc"]})
        out["sweeps"][name] = sweep
        if name == "labeled":
            rules = {"true_stop_balanced": max(sweep, key=lambda r: (r["stop_true_balanced"], -r["k"]))}
        else:
            ok = [r for r in sweep if r["stop_acc"] >= base_stop_acc - ACC_DROP_TOL]
            rules = {"acc_drop": max(ok, key=lambda r: r["k"]),
                     "bal_acc": max(sweep, key=lambda r: (r["stop_bal_acc"], -r["k"]))}
        out["chosen"][name] = {rule: {k: r[k] for k in ("k", "test_acc", "test_wga", "test_mismatched_acc",
                                                        "test_matched_acc")} for rule, r in rules.items()}
    return out
