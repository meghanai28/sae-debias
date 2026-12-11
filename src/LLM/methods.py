"""Methods on the cached features: ERM probe, label-free group inference, DFR, labeled references.

Everything works on arrays (pooled residuals H, pooled SAE codes Z, labels), so a seed takes
minutes once the Gemma pass is cached, and the tests can use synthetic arrays.

What each row may read (the `supervision` tag in the results):
    label_free              class labels only (professor / nurse), like every Phase 1 method
    group_labels_selection  DIAGNOSTIC: trains on inferred groups, picks C with the TRUE groups
    group_labels            reference: the true aligned / conflicting split (DFR oracle)
    gender_labels           reference: gender labels (LEACE, labeled SAE oracle)

Grouping rules (label-free unless noted). Each is fit on the score half and gives, per example,
a hard flag (conflicting or not), a soft membership q in [0, 1] when it has one, and a
continuous score (for AUROC):
    sae_knn       Phase 1 rule (core/groups.py): an example is conflicting when it is an outlier
                  within its class in SAE code space, 1 - mean cosine to its `knn` nearest
                  same-class score-half codes, cutoff median + mad_k * 1.4826 * MAD per class.
    sae_knn_dw    the same on DECISION-WEIGHTED codes: latent j scaled by |W_dec[j] . w|, how far
                  one unit of it moves the ERM logit. Variation the probe ignores stops counting.
    raw_knn       the same on the standardized residual (no SAE): does the SAE help at all?
    sae_gmm       within each class, a 2-component Gaussian mixture on the top PCA components of
                  the codes; the lighter component is "conflicting" (GEORGE-style clustering,
                  Sohoni et al. 2020). Meant for minorities that resemble each other (male nurses),
                  which a nearest-neighbour outlier rule misses.
    sae_gmm_dw    the same on decision-weighted codes
    raw_gmm       the same on the standardized residual
    erm_errors    conflicting = misclassified by the ERM probe (JTT-style; no SAE)
    sae_knn_conf  as many examples per class as sae_knn flags, but ranked by the average of the
                  sae_knn score rank and the ERM error-probability rank (precision-first)
    oracle        the true split (reference)
Soft memberships: kNN rules use sigmoid((score - cutoff) / MAD); mixtures use the posterior of
the lighter component; erm_errors uses 1 - p(y | x).

Two ways to use a grouping:

DFR (Kirichenko et al., 2023): L1 logistic regression on the standardized residual (scaler fit on
the ERM training set), fit on the score half with each (class, aligned/conflicting) pseudo-group
given equal total weight (example weights instead of DFR's resampling; same objective in
expectation). C from the official grid, chosen by the worst pseudo-group accuracy on the stop half.

LEACE (Belrose et al., 2023) on INFERRED gender: with two classes and two genders, aligned means
gender == label and conflicting means the other gender, so every grouping gives a pseudo-gender
label. LEACE erases it (official LeaceFitter, fit on a pseudo-group-balanced subsample of the score
half, as the Phase 1 oracle is fit on a group-balanced subsample) and the edit is folded into the
ERM probe, as in Phase 1 Track 2. This needs a binary shortcut: on Colored MNIST "conflicting" does
not say which of the 9 other colors an image has. If a rule leaves a pseudo-group with fewer than 2
examples, the row is the unedited probe, marked `skipped`.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.mixture import GaussianMixture

from LLM.data import GROUP_NAMES, Splits, group_id

C_GRID = (1.0, 0.7, 0.3, 0.1, 0.07, 0.03, 0.01)       # official DFR grid
LABEL_FREE_RULES = ("sae_knn", "sae_knn_dw", "raw_knn", "sae_gmm", "sae_gmm_dw", "raw_gmm",
                    "erm_errors", "sae_knn_conf")


@dataclass
class Config:
    knn: int = 10
    mad_k: float = 8.0
    gmm_pca: int = 20
    erm_c: float = 1.0
    group_codes: str = "mean"                    # pooled SAE codes the grouping rules read: mean | max
    oracle_ks: Tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64)
    c_grid: Tuple[float, ...] = C_GRID


# ----------------------------------------------------------------------------
# Probe and metrics
# ----------------------------------------------------------------------------

@dataclass
class Probe:
    """Binary logistic regression on standardized features: logit = ((h - mean) / scale) . w + b."""
    mean: np.ndarray
    scale: np.ndarray
    w: np.ndarray
    b: float

    def logit(self, H: np.ndarray) -> np.ndarray:
        return ((H - self.mean) / self.scale) @ self.w + self.b

    def predict(self, H: np.ndarray) -> np.ndarray:
        return (self.logit(H) > 0).astype(np.int64)

    def p_true(self, H: np.ndarray, y: np.ndarray) -> np.ndarray:
        p1 = _sigmoid(self.logit(H))
        return np.where(y == 1, p1, 1.0 - p1)

    def raw_direction(self) -> np.ndarray:
        """d logit / d h in raw (unstandardized) units."""
        return self.w / self.scale


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


def fit_scaler(H: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mean, scale = H.mean(0), H.std(0)
    scale[scale < 1e-8] = 1.0
    return mean, scale


def _l1_logreg(C: float) -> LogisticRegression:
    """DFR's L1 liblinear model. scikit-learn 1.8 deprecated `penalty` in favour of `l1_ratio`;
    older versions ignore `l1_ratio` unless penalty='elasticnet'."""
    import sklearn
    major, minor = (int(x) for x in sklearn.__version__.split(".")[:2])
    if (major, minor) >= (1, 8):
        return LogisticRegression(l1_ratio=1.0, solver="liblinear", C=C)
    return LogisticRegression(penalty="l1", solver="liblinear", C=C)


def fit_probe(H: np.ndarray, y: np.ndarray, *, C: float = 1.0, l1: bool = False,
              sample_weight: Optional[np.ndarray] = None,
              scaler: Optional[Tuple[np.ndarray, np.ndarray]] = None) -> Probe:
    mean, scale = scaler if scaler is not None else fit_scaler(H)
    X = (H - mean) / scale
    lr = _l1_logreg(C) if l1 else LogisticRegression(C=C, max_iter=5000)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        lr.fit(X, y, sample_weight=sample_weight)
    return Probe(mean, scale, lr.coef_[0].astype(np.float64), float(lr.intercept_[0]))


def evaluate(pred: np.ndarray, y: np.ndarray, a: np.ndarray, names: Sequence[str] = GROUP_NAMES) -> dict:
    correct = pred == y
    g = group_id(y, a)
    group_acc = {names[k]: float(correct[g == k].mean()) for k in range(4) if (g == k).any()}
    conf = y != a
    aligned = float(correct[~conf].mean()) if (~conf).any() else float("nan")
    conflicting = float(correct[conf].mean()) if conf.any() else float("nan")
    return {"acc": float(correct.mean()), "wga": float(min(group_acc.values())), "group_acc": group_acc,
            "aligned_acc": aligned, "conflicting_acc": conflicting, "gap": aligned - conflicting}


# ----------------------------------------------------------------------------
# Representations and grouping rules
# ----------------------------------------------------------------------------

def unit_rows(X: np.ndarray) -> np.ndarray:
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)


def decision_weights(probe: Probe, W_dec: np.ndarray) -> np.ndarray:
    """|W_dec[j] . w_raw| per SAE latent: how far one unit of latent j moves the ERM logit."""
    return np.abs(W_dec.astype(np.float64) @ probe.raw_direction()).astype(np.float32)


@dataclass
class KnnOutlier:
    knn: int = 10
    mad_k: float = 8.0
    ref: Dict[int, np.ndarray] = field(default_factory=dict)
    thr: Dict[int, float] = field(default_factory=dict)
    spread: Dict[int, float] = field(default_factory=dict)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "KnnOutlier":
        self.ref = {int(c): X[y == c] for c in np.unique(y)}
        s = self.score(X, y, fit=True)
        for c in self.ref:
            v = s[y == c]
            med = float(np.median(v))
            mad = 1.4826 * float(np.median(np.abs(v - med)))
            self.thr[c], self.spread[c] = med + self.mad_k * mad, max(mad, 1e-12)
        return self

    def score(self, X: np.ndarray, y: np.ndarray, fit: bool = False) -> np.ndarray:
        """1 - mean cosine to the knn nearest same-class reference rows (self excluded on the fit split)."""
        out = np.zeros(len(X))
        for c, ref in self.ref.items():
            rows = np.where(y == c)[0]
            if len(rows) == 0:
                continue
            k = min(self.knn + int(fit), len(ref))
            sims = -np.sort(-(X[rows] @ ref.T), axis=1)[:, :k]
            if fit:
                sims = sims[:, 1:]
            if sims.shape[1]:
                out[rows] = 1.0 - sims.mean(1)
        return out

    def assign(self, X: np.ndarray, y: np.ndarray, fit: bool = False):
        s = self.score(X, y, fit)
        thr = np.array([self.thr[int(c)] for c in y])
        spread = np.array([self.spread[int(c)] for c in y])
        return s > thr, _sigmoid((s - thr) / spread), s


@dataclass
class GmmSplit:
    n_pca: int = 20
    seed: int = 0
    models: Dict[int, tuple] = field(default_factory=dict)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GmmSplit":
        for c in np.unique(y):
            Xc = X[y == c]
            n_comp = max(1, min(self.n_pca, Xc.shape[0] - 1, Xc.shape[1]))
            pca = PCA(n_components=n_comp, random_state=self.seed).fit(Xc)
            gmm = GaussianMixture(2, covariance_type="diag", n_init=5, reg_covar=1e-6,
                                  random_state=self.seed).fit(pca.transform(Xc))
            self.models[int(c)] = (pca, gmm, int(np.argmin(gmm.weights_)))
        return self

    def assign(self, X: np.ndarray, y: np.ndarray, fit: bool = False):
        q = np.zeros(len(X))
        for c, (pca, gmm, minor) in self.models.items():
            rows = y == c
            if rows.any():
                q[rows] = gmm.predict_proba(pca.transform(X[rows]))[:, minor]
        return q > 0.5, q, q


def _rank_within_class(v: np.ndarray, y: np.ndarray) -> np.ndarray:
    r = np.zeros(len(v))
    for c in np.unique(y):
        rows = np.where(y == c)[0]
        r[rows] = np.argsort(np.argsort(v[rows], kind="stable"), kind="stable") / max(len(rows) - 1, 1)
    return r


def conf_reranked(knn_flags: np.ndarray, knn_score: np.ndarray, err_prob: np.ndarray, y: np.ndarray):
    """Flag as many per class as the kNN rule, ranked by the mean of the two within-class ranks."""
    combined = 0.5 * (_rank_within_class(knn_score, y) + _rank_within_class(err_prob, y))
    flags = np.zeros(len(y), dtype=bool)
    for c in np.unique(y):
        rows = np.where(y == c)[0]
        n_c = int(knn_flags[rows].sum())
        if n_c:
            flags[rows[np.argsort(-combined[rows], kind="stable")[:n_c]]] = True
    return flags, None, combined


def grouping_quality(flags: np.ndarray, score: Optional[np.ndarray], true_conf: np.ndarray,
                     y: np.ndarray) -> dict:
    """Pseudo-groups vs the TRUE aligned/conflicting split. Diagnostic only."""
    tp = int((flags & true_conf).sum())
    n_pred, n_true = int(flags.sum()), int(true_conf.sum())
    out = {"precision": tp / n_pred if n_pred else 0.0, "recall": tp / n_true if n_true else 0.0,
           "n_flagged": n_pred, "n_true": n_true}
    if score is not None:
        aucs = [roc_auc_score(true_conf[y == c], score[y == c]) for c in np.unique(y)
                if 0 < true_conf[y == c].sum() < (y == c).sum()]
        out["auroc"] = float(np.mean(aucs)) if aucs else None
    return out


# ----------------------------------------------------------------------------
# DFR on (pseudo-)groups
# ----------------------------------------------------------------------------

def group_balanced_weights(y: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Example weights giving every (class, aligned/conflicting) group the same total weight.
    q = P(conflicting) per example (0/1 for hard groups). Weights sum to len(y)."""
    parts = []
    for c in np.unique(y):
        rows = np.where(y == c)[0]
        for mem in (q[rows], 1.0 - q[rows]):
            if mem.sum() > 1e-9:
                parts.append((rows, mem / mem.sum()))
    w = np.zeros(len(y))
    for rows, share in parts:
        w[rows] += share
    return w * len(y) / len(parts)


def soft_group_accs(correct: np.ndarray, y: np.ndarray, q: np.ndarray) -> List[float]:
    accs = []
    for c in np.unique(y):
        r = y == c
        for mem in (q[r], 1.0 - q[r]):
            if mem.sum() > 1e-9:
                accs.append(float((mem * correct[r]).sum() / mem.sum()))
    return accs


def dfr(H_fit, y_fit, q_fit, H_sel, y_sel, q_sel, *, scaler, c_grid=C_GRID) -> Tuple[Probe, dict]:
    w = group_balanced_weights(y_fit, q_fit)
    probes, configs = [], []
    for C in c_grid:
        p = fit_probe(H_fit, y_fit, C=C, l1=True, sample_weight=w, scaler=scaler)
        correct = p.predict(H_sel) == y_sel
        probes.append(p)
        configs.append({"C": C, "sel_worst_group_acc": min(soft_group_accs(correct, y_sel, q_sel)),
                        "sel_acc": float(correct.mean())})
    best = max(range(len(configs)), key=lambda i: configs[i]["sel_worst_group_acc"])
    return probes[best], {"C": configs[best]["C"], "configs": configs,
                          "fit_conflicting_mass": float(np.sum(q_fit))}


# ----------------------------------------------------------------------------
# Labeled references
# ----------------------------------------------------------------------------

def gender_latent_ranking(Z: np.ndarray, y: np.ndarray, a: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """SAE latents ranked by how well they separate genders WITHIN each profession (reads gender
    labels): sum over classes of |mean(female) - mean(male)| / std."""
    score = np.zeros(Z.shape[1])
    for c in np.unique(y):
        r = y == c
        z1, z0 = Z[r & (a == 1)], Z[r & (a == 0)]
        if len(z1) and len(z0):
            score += np.abs(z1.mean(0) - z0.mean(0)) / (Z[r].std(0) + 1e-6)
    return np.argsort(-score, kind="stable"), score


def ablate_latents(H: np.ndarray, Z_mean: np.ndarray, W_dec: np.ndarray, latents: Sequence[int]) -> np.ndarray:
    """Zero SAE latents on every token, then pool: exact on mean-pooled caches (see gemma.py)."""
    lat = np.asarray(latents, dtype=np.int64)
    if len(lat) == 0:
        return H
    return H - Z_mean[:, lat].astype(np.float64) @ W_dec[lat].astype(np.float64)


def leace_affine(H: np.ndarray, a: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Official LEACE eraser (concept-erasure LeaceFitter) as x -> A x + c."""
    import torch
    from sae_debias.baselines.track2.leace import leace_edit
    A, c = leace_edit(torch.as_tensor(H), torch.as_tensor(a))
    return A.numpy().astype(np.float64), c.numpy().astype(np.float64)


# ----------------------------------------------------------------------------
# One seed
# ----------------------------------------------------------------------------

def run_seed(feats: Dict[str, np.ndarray], W_dec: np.ndarray, y_all: np.ndarray, a_all: np.ndarray,
             splits: Splits, cfg: Config, seed: int, log=print,
             group_names: Sequence[str] = GROUP_NAMES) -> dict:
    """Every row for one seed. `feats`: resid [N, d], codes_mean [N, m], codes_<group_codes> [N, m]."""
    from sae_debias.baselines._head import balanced_group_indices

    rng = np.random.RandomState(seed)
    names = ("train", "score", "stop", "test")
    idx = {s: getattr(splits, s) for s in names}
    H = {s: np.asarray(feats["resid"][idx[s]], dtype=np.float64) for s in names}
    Zm = {s: np.asarray(feats["codes_mean"][idx[s]], dtype=np.float32) for s in names}
    Zg = {s: np.asarray(feats[f"codes_{cfg.group_codes}"][idx[s]], dtype=np.float32) for s in ("score", "stop")}
    y = {s: y_all[idx[s]] for s in names}
    a = {s: a_all[idx[s]] for s in names}
    true_conf = {s: y[s] != a[s] for s in names}
    rows: List[dict] = []

    def add(method, family, supervision, pred, **extra):
        rows.append({"method": method, "family": family, "supervision": supervision,
                     **evaluate(pred, y["test"], a["test"], group_names), "extra": extra})

    # --- unedited ERM probe -------------------------------------------------------------
    erm = fit_probe(H["train"], y["train"], C=cfg.erm_c)
    add("erm", "erm", "label_free", erm.predict(H["test"]))
    scaler = (erm.mean, erm.scale)
    erm_wrong = {s: erm.predict(H[s]) != y[s] for s in ("score", "stop")}
    log(f"  ERM: test acc {rows[0]['acc']:.3f}, WGA {rows[0]['wga']:.3f}, gap {rows[0]['gap']:.3f}; "
        f"{int(erm_wrong['score'].sum())} score-half mistakes")

    # --- label-free group inference -------------------------------------------------------
    dw = decision_weights(erm, W_dec)
    reps = {}
    for s in ("score", "stop"):
        reps[("raw", s)] = unit_rows((H[s] - erm.mean) / erm.scale)
        reps[("sae", s)] = unit_rows(Zg[s])
        reps[("sae_dw", s)] = unit_rows(Zg[s] * dw)
    groupings: Dict[str, Dict[str, tuple]] = {}
    specs = {"sae_knn": ("knn", "sae"), "sae_knn_dw": ("knn", "sae_dw"), "raw_knn": ("knn", "raw"),
             "sae_gmm": ("gmm", "sae"), "sae_gmm_dw": ("gmm", "sae_dw"), "raw_gmm": ("gmm", "raw")}
    for name, (kind, rep) in specs.items():
        rule = (KnnOutlier(cfg.knn, cfg.mad_k) if kind == "knn" else GmmSplit(cfg.gmm_pca, seed))
        rule.fit(reps[(rep, "score")], y["score"])
        groupings[name] = {s: rule.assign(reps[(rep, s)], y[s], fit=(s == "score")) for s in ("score", "stop")}
    groupings["erm_errors"] = {}
    groupings["sae_knn_conf"] = {}
    for s in ("score", "stop"):
        err_prob = 1.0 - erm.p_true(H[s], y[s])
        groupings["erm_errors"][s] = (erm_wrong[s], err_prob, err_prob)
        kf, _, ks = groupings["sae_knn"][s]
        groupings["sae_knn_conf"][s] = conf_reranked(kf, ks, err_prob, y[s])
    groupings["oracle"] = {s: (true_conf[s], None, None) for s in ("score", "stop")}   # sanity row
    quality = {name: {s: grouping_quality(g[s][0], g[s][2], true_conf[s], y[s]) for s in ("score", "stop")}
               for name, g in groupings.items()}

    # --- DFR on each grouping -------------------------------------------------------------
    def run_dfr(q_fit, q_sel):
        return dfr(H["score"], y["score"], q_fit, H["stop"], y["stop"], q_sel, scaler=scaler, c_grid=cfg.c_grid)

    tq = {s: true_conf[s].astype(np.float64) for s in ("score", "stop")}
    for name in LABEL_FREE_RULES:
        (f_sc, q_sc, _), (f_st, q_st, _) = groupings[name]["score"], groupings[name]["stop"]
        probe, info = run_dfr(f_sc.astype(np.float64), f_st.astype(np.float64))
        add(f"dfr[{name}]", "dfr_inferred", "label_free", probe.predict(H["test"]),
            dfr=info, grouping=quality[name])
        if q_sc is not None:
            probe, info = run_dfr(q_sc, q_st)
            add(f"dfr[{name}|soft]", "dfr_inferred", "label_free", probe.predict(H["test"]),
                dfr=info, grouping=quality[name])
        probe, info = run_dfr(f_sc.astype(np.float64), tq["stop"])
        add(f"dfr[{name}|select=true]", "diagnostic", "group_labels_selection", probe.predict(H["test"]), dfr=info)
    probe, info = run_dfr(tq["score"], tq["stop"])
    add("dfr[oracle]", "reference", "group_labels", probe.predict(H["test"]), dfr=info)
    probe, info = run_dfr(tq["score"], groupings["sae_knn"]["stop"][0].astype(np.float64))
    add("dfr[oracle|select=sae_knn]", "diagnostic", "group_labels", probe.predict(H["test"]), dfr=info)

    # --- LEACE on inferred gender (label-free), and the same with true gender ---------------
    def leace_row(method, family, supervision, conflicting):
        a_hat = np.where(conflicting, 1 - y["score"], y["score"])
        groups = group_id(y["score"], a_hat)
        if (np.bincount(groups, minlength=4) < 2).any():
            add(method, family, supervision, erm.predict(H["test"]),
                skipped="a pseudo-group has fewer than 2 examples; unedited probe")
            return
        bal = balanced_group_indices(groups, rng)
        A_, c_ = leace_affine(H["score"][bal], a_hat[bal])
        add(method, family, supervision, erm.predict(H["test"] @ A_.T + c_), n_fit=int(len(bal)))

    for name in LABEL_FREE_RULES:
        leace_row(f"leace[{name}]", "leace_inferred", "label_free", groupings[name]["score"][0])
    leace_row("leace[oracle]", "reference", "gender_labels", true_conf["score"])

    # --- labeled references on more data: LEACE on gender, labeled SAE oracle ---------------
    # Fit on the ERM training set + score half (true gender), the strongest version of each.
    H_fit = np.concatenate([H["train"], H["score"]])
    y_fit = np.concatenate([y["train"], y["score"]])
    a_fit = np.concatenate([a["train"], a["score"]])
    bal = balanced_group_indices(group_id(y_fit, a_fit), rng)
    A, c = leace_affine(H_fit[bal], a_fit[bal])
    erase = lambda X: X @ A.T + c
    add("leace_gender", "reference", "gender_labels", erm.predict(erase(H["test"])), n_fit=int(len(bal)))
    retrained = fit_probe(erase(H["train"]), y["train"], C=cfg.erm_c)
    add("leace_gender|retrain", "reference", "gender_labels", retrained.predict(erase(H["test"])), n_fit=int(len(bal)))

    order, gscore = gender_latent_ranking(np.concatenate([Zm["train"], Zm["score"]]), y_fit, a_fit)
    sweep = []
    for k in cfg.oracle_ks:
        lat = order[:k]
        stop_wga = evaluate(erm.predict(ablate_latents(H["stop"], Zm["stop"], W_dec, lat)), y["stop"], a["stop"], group_names)["wga"]
        test = evaluate(erm.predict(ablate_latents(H["test"], Zm["test"], W_dec, lat)), y["test"], a["test"], group_names)
        sweep.append({"k": k, "stop_wga": stop_wga, "test_acc": test["acc"], "test_wga": test["wga"]})
    k_best = max(sweep, key=lambda r: r["stop_wga"])["k"]
    lat = order[:k_best]
    top = [{"latent": int(j), "score": float(gscore[j])} for j in order[:10]]
    add("sae_gender_oracle", "reference", "gender_labels",
        erm.predict(ablate_latents(H["test"], Zm["test"], W_dec, lat)), k=k_best, sweep=sweep, top_latents=top)
    retrained = fit_probe(ablate_latents(H["train"], Zm["train"], W_dec, lat), y["train"], C=cfg.erm_c)
    add("sae_gender_oracle|retrain", "reference", "gender_labels",
        retrained.predict(ablate_latents(H["test"], Zm["test"], W_dec, lat)), k=k_best)

    sizes = {s: {group_names[k]: int((group_id(y[s], a[s]) == k).sum()) for k in range(4)} for s in names}
    return {"rows": rows, "grouping_quality": quality, "sizes": sizes,
            "erm_score_mistakes": int(erm_wrong["score"].sum()),
            "erm_score_mistakes_conflicting": int((erm_wrong["score"] & true_conf["score"]).sum())}
