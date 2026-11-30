"""DFR: Deep Feature Reweighting (Kirichenko et al., ICLR 2023). Track 2 REFERENCE baseline (uses group labels).

Matches the official DFR(Val) code (github.com/PolinaKirichenko/deep_feature_reweighting,
dfr_evaluate_spurious.py, defaults balance_dfr_val=True, notrain_dfr_val=True):
  tune  (`dfr_on_validation_tune`, num_retrains=1):
      group-balanced subset of the tuning half -> StandardScaler fit on that subset ->
      sklearn LogisticRegression(penalty="l1", solver="liblinear", C) for
      C in [1, 0.7, 0.3, 0.1, 0.07, 0.03, 0.01] (class weights {1, 1}) ->
      pick C by worst-group accuracy on the other half
  final (`dfr_on_validation_eval`, num_retrains=20):
      StandardScaler fit on the ERM TRAINING-set embeddings; 20 fits with the best C,
      each on a fresh group-balanced subset; average coef_ and intercept_
One deliberate change for split discipline: the official final fits draw balanced
subsets from the WHOLE validation set; here they come from the score half only, so DFR
never trains on the stop half that every method uses for selection.
Multiclass: the official code ran liblinear on multiclass data, which in the scikit-learn
versions it was written for meant one-vs-rest automatically; scikit-learn >= 1.5 requires that
to be explicit, so for 3+ classes the same L1 liblinear model is wrapped in OneVsRestClassifier.
"""

from __future__ import annotations

from typing import Sequence, Union

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import StandardScaler
from torch import nn

from sae_debias.baselines._head import balanced_group_indices, collect_features, install_head
from sae_debias.core.interfaces import MethodResult, make_result

C_OPTIONS = (1.0, 0.7, 0.3, 0.1, 0.07, 0.03, 0.01)     # official WaterBirds/default grid, REG = "l1"
NUM_RETRAINS = 20


def _logreg(c: float) -> LogisticRegression:
    return LogisticRegression(penalty="l1", C=c, solver="liblinear")


def _fit(c: float, X: np.ndarray, y: np.ndarray, n_classes: int):
    """Official L1 liblinear fit; one-vs-rest for 3+ classes. Returns (model, W, b) with W, b as
    full n_classes-row arrays (classes absent from y get a very negative intercept). For 2 classes
    it returns sklearn's single row, which _as_head expands."""
    present = np.unique(y)
    if len(present) == 2 and n_classes == 2:
        m = _logreg(c).fit(X, y)
        return m, m.coef_, m.intercept_
    if len(present) > 2:
        m = OneVsRestClassifier(_logreg(c)).fit(X, y)
        coef = np.vstack([e.coef_ for e in m.estimators_])
        intercept = np.concatenate([e.intercept_ for e in m.estimators_])
        rows = m.classes_
    else:                                                     # degenerate: <= 2 classes present of many
        m = _logreg(c).fit(X, y)
        coef, intercept, rows = m.coef_, m.intercept_, present[-coef.shape[0]:]
    W = np.zeros((n_classes, X.shape[1]))
    b = np.full(n_classes, -1e4)
    W[rows], b[rows] = coef, intercept
    return m, W, b


def _wga(preds: np.ndarray, y: np.ndarray, g: np.ndarray) -> float:
    return float(min((preds == y)[g == k].mean() for k in np.unique(g)))


def _as_head(coef: np.ndarray, intercept: np.ndarray, n_classes: int):
    """sklearn -> logits. Binary liblinear gives one row w (decision = w.x + b for class 1)."""
    if n_classes == 2 and coef.shape[0] == 1:
        W = np.vstack([np.zeros_like(coef[0]), coef[0]])
        b = np.array([0.0, intercept[0]])
    else:
        W, b = coef, intercept
    return torch.tensor(W, dtype=torch.float64), torch.tensor(b, dtype=torch.float64)


def dfr(model: nn.Module, fit_loader, stop_loader, scaler_loader, *, n_classes: int,
        c_options: Sequence[float] = C_OPTIONS, num_retrains: int = NUM_RETRAINS, seed: int = 0,
        device: Union[str, torch.device] = "cpu") -> MethodResult:
    """fit_loader: score half (balanced fits). stop_loader: stop half (choose C).
    scaler_loader: ERM training data (official final StandardScaler)."""
    model = model.to(device)
    H, y, g, _ = (t.numpy() for t in collect_features(model, fit_loader, device))
    Hs, ys, gs, _ = (t.numpy() for t in collect_features(model, stop_loader, device))
    H_train = collect_features(model, scaler_loader, device)[0].numpy()
    rng = np.random.RandomState(seed)

    # --- tune C (official dfr_on_validation_tune, num_retrains=1) ---
    idx = balanced_group_indices(g, rng)
    scaler = StandardScaler().fit(H[idx])
    x_tr, x_st = scaler.transform(H[idx]), scaler.transform(Hs)
    configs = []
    for c in c_options:
        lr, _, _ = _fit(c, x_tr, y[idx], n_classes)
        preds = lr.predict(x_st)
        configs.append({"C": c, "stop_wga": _wga(preds, ys, gs), "stop_acc": float((preds == ys).mean())})
    best = max(configs, key=lambda r: r["stop_wga"])          # first maximum, like np.argmax

    # --- final fit (official dfr_on_validation_eval, num_retrains=20) ---
    scaler_final = StandardScaler().fit(H_train)
    coefs, intercepts = [], []
    for _ in range(num_retrains):
        idx = balanced_group_indices(g, rng)
        _, coef, intercept = _fit(best["C"], scaler_final.transform(H[idx]), y[idx], n_classes)
        coefs.append(coef)
        intercepts.append(intercept)
    W, b = _as_head(np.mean(coefs, axis=0), np.mean(intercepts, axis=0), n_classes)
    install_head(model, W, b, torch.tensor(scaler_final.mean_), torch.tensor(scaler_final.scale_))

    return make_result(
        model, 0,
        method_name="dfr",
        kind="reference",
        uses_group_labels=True,
        is_reference_row=True,
        modifies_backbone=False,
        refits_head=True,
        notes=(f"DFR(Val), official procedure: L1 logistic regression (liblinear, C={best['C']}) on "
               f"group-balanced subsets of the score half, {num_retrains} fits averaged; C chosen by "
               "stop-half worst-group accuracy (uses group labels)"),
        extra={"selection": "group_labeled_wga", "selected": best, "configs": configs,
               "n_per_group": int(len(idx) // len(np.unique(g))), "num_retrains": num_retrains},
    )
