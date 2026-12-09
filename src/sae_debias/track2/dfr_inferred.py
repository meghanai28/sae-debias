"""DFR on INFERRED groups: label-free last-layer retraining (Track 2, our method).

Same procedure as the DFR reference row (baselines/track2/dfr.py, official DFR(Val) code), with
the true group labels replaced by pseudo-groups from core.groups:

  1. Fit the pseudo-group rule on the score half (default: within-class kNN outliers in SAE code
     space; see core.groups for the ablations). Class labels only.
  2. Tune C: one L1 logistic regression per C on a pseudo-group-balanced sample of the score half;
     pick C by worst PSEUDO-group accuracy on the stop half (pseudo-groups assigned with the rule
     fitted in step 1). No group labels.
  3. Final: StandardScaler fit on the ERM training embeddings, `num_retrains` fits with the best C
     on fresh pseudo-group-balanced samples of the score half, coefficients averaged, folded into
     the classifier. The CNN backbone is untouched.

Balancing (`balance`):
  "upsample" (default): every pseudo-group contributes the same number of examples, drawn WITH
      replacement (len(score half) / n_groups each). Same expected objective as group-balanced
      reweighting, and no data is thrown away. Needed here because conflicting groups are tiny
      (~2% of the data).
  "subsample": the official DFR rule (keep min-group-size examples per group). With ~10 conflicting
      images per class this trains on ~200 examples; kept for comparison.

source="oracle" runs the same procedure on the TRUE aligned/conflicting split (2 groups per class):
a reference row that reads group labels, for separating grouping quality from retraining quality.

How well the pseudo-groups match the real aligned/conflicting split is logged under
extra["grouping_quality"] (score and stop halves). That uses group labels and is a diagnostic only.
"""

from __future__ import annotations

from typing import Callable, Optional, Sequence, Union

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn

from sae_debias.baselines._head import balanced_group_indices, collect_features, install_head

BALANCE_MODES = ("upsample", "subsample")


def balanced_sample(groups: np.ndarray, rng: np.random.RandomState, mode: str = "upsample") -> np.ndarray:
    """Indices giving every group the same weight. upsample: len(groups) // n_groups draws with
    replacement per group. subsample: official DFR (min group size per group, no replacement)."""
    if mode == "subsample":
        return balanced_group_indices(groups, rng)
    if mode != "upsample":
        raise ValueError(f"balance must be one of {BALANCE_MODES}, got {mode!r}")
    groups = np.asarray(groups)
    present = np.unique(groups)
    per_group = max(1, len(groups) // len(present))
    return np.concatenate([rng.choice(np.where(groups == k)[0], per_group, replace=True) for k in present])
from sae_debias.baselines.track2.dfr import C_OPTIONS, NUM_RETRAINS, _as_head, _fit, _wga
from sae_debias.core.groups import fit_group_inferer, grouping_quality, infer_groups
from sae_debias.core.interfaces import MethodResult, make_result


def dfr_inferred(model: nn.Module, fit_loader, stop_loader, scaler_loader, *, n_classes: int,
                 source: str = "sae_knn", sae: Optional[nn.Module] = None, max_latents: int = 32,
                 knn: int = 10, mad_k: float = 8.0,
                 true_conflict: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
                 balance: str = "upsample",
                 c_options: Sequence[float] = C_OPTIONS, num_retrains: int = NUM_RETRAINS,
                 seed: int = 0, method_name: Optional[str] = None,
                 device: Union[str, torch.device] = "cpu") -> MethodResult:
    """fit_loader: score half (pseudo-group rule + balanced fits). stop_loader: stop half (choose C).
    scaler_loader: ERM training data (official final StandardScaler).
    true_conflict: maps TRUE group ids to a conflicting mask; used only for the logged diagnostic."""
    model = model.to(device)
    if sae is not None:
        sae = sae.to(device)
    inferer = fit_group_inferer(model, fit_loader, n_classes=n_classes, source=source, sae=sae,
                                max_latents=max_latents, knn=knn, mad_k=mad_k,
                                true_conflict=true_conflict, device=device)
    H, y, g_true, pg, conf = infer_groups(model, inferer, fit_loader, sae=sae, device=device)
    Hs, ys, gs_true, pgs, confs = infer_groups(model, inferer, stop_loader, sae=sae, device=device)
    H, y, pg = H.numpy(), y.numpy(), pg.numpy()
    Hs, ys, pgs = Hs.numpy(), ys.numpy(), pgs.numpy()
    H_train = collect_features(model, scaler_loader, device)[0].numpy()
    rng = np.random.RandomState(seed)

    # --- tune C on the stop half by worst PSEUDO-group accuracy ---
    idx = balanced_sample(pg, rng, balance)
    scaler = StandardScaler().fit(H[idx])
    x_tr, x_st = scaler.transform(H[idx]), scaler.transform(Hs)
    configs = []
    for c in c_options:
        lr, _, _ = _fit(c, x_tr, y[idx], n_classes)
        preds = lr.predict(x_st)
        configs.append({"C": c, "stop_pseudo_wga": _wga(preds, ys, pgs),
                        "stop_acc": float((preds == ys).mean())})
    best = max(configs, key=lambda r: r["stop_pseudo_wga"])

    # --- final fit, as the official DFR(Val) eval ---
    scaler_final = StandardScaler().fit(H_train)
    coefs, intercepts = [], []
    for _ in range(num_retrains):
        idx = balanced_sample(pg, rng, balance)
        _, coef, intercept = _fit(best["C"], scaler_final.transform(H[idx]), y[idx], n_classes)
        coefs.append(coef)
        intercepts.append(intercept)
    W, b = _as_head(np.mean(coefs, axis=0), np.mean(intercepts, axis=0), n_classes)
    install_head(model, W, b, torch.tensor(scaler_final.mean_), torch.tensor(scaler_final.scale_))

    counts = np.bincount(pg, minlength=2 * n_classes)
    extra = {
        "selection": "label_free_pseudo_wga",
        "group_source": source,
        "balance": balance,
        "selected": best,
        "configs": configs,
        "n_per_group": int(len(idx) // len(np.unique(pg))),
        "n_unique_per_group_min": int(counts[counts > 0].min()),
        "num_retrains": num_retrains,
        "pseudo_group_counts_score": counts.tolist(),
        "n_conflicting_score": int(conf.sum()),
        "n_conflicting_stop": int(confs.sum()),
        "harmful_latents": inferer.harmful_latents,
        "owners": inferer.owners,
        "knn": knn if source == "sae_knn" else None,
        "mad_k": mad_k if source == "sae_knn" else None,
        "thresholds": inferer.thresholds,
    }
    if true_conflict is not None:
        extra["grouping_quality"] = {"score": grouping_quality(conf, true_conflict(g_true)),
                                     "stop": grouping_quality(confs, true_conflict(gs_true)),
                                     "note": "Diagnostic only: compares pseudo-groups to TRUE groups."}

    name = method_name or ("dfr_inferred" if source == "sae_knn" else f"dfr_inferred_{source}")
    oracle = source == "oracle"
    return make_result(
        model, 0,
        method_name=name,
        kind="reference" if oracle else "head_retrain_or_tune",
        uses_group_labels=oracle,
        is_reference_row=oracle,
        modifies_backbone=False,
        refits_head=True,
        notes=(f"DFR(Val) procedure on pseudo-groups (source={source}, 2 per class: aligned/conflicting, "
               f"balance={balance}); L1 logistic regression (liblinear, C={best['C']}) on pseudo-group-balanced "
               f"samples of the score half, {num_retrains} fits averaged; C chosen by stop-half worst "
               "pseudo-group accuracy. " + ("Reads TRUE group labels (reference)." if oracle else "No group labels.")),
        extra=extra,
    )
