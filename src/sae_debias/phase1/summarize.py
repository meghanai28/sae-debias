"""Summarize Phase 1 runs into readable tables: a Markdown report + a CSV of every row.

Usage (from the repo root):
    python -m sae_debias.phase1.cli summarize --runs-dir runs
    python -m sae_debias.phase1.cli summarize --runs-dir runs --out runs/summary.md

Reads every matching file under --runs-dir (recursively):
    stop_seed*.json                Track 1: neuron pruning + label-free stopping rules
    track2_seed*[_center][_recal]  Track 2: direction projection + Track 2 baselines
                                   (one section per variant, e.g. with/without --recalibrate)
    jtt_seed*.json                 JTT: reference baseline shown in both tracks

Report sections:
    0. Consistency checks: seeds, machines/PyTorch versions, data fingerprints, data settings.
       Warns when runs were produced on different machines or with different data.
    1. Unedited ERM model (the starting point every method edits).
    2. Track 1 tables, 3. Track 2 tables (see "How to read" in the report itself).
All numbers are mean ± std over seeds; confidence intervals are paired bootstrap 95% CIs over
seeds (sae_debias.core.protocol.paired_bootstrap_ci), pairing runs that share a seed.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from sae_debias.core.protocol import paired_bootstrap_ci

GROUP_COLS = ("matched acc %", "mismatched acc %")
_N_ATTR = 10   # values of the spurious attribute; set from the run logs in summarize()
TRACK1_BUDGETS = (8, 16, 32, 64)

HOW_TO_READ = """\
**How to read this report**

- **Groups** are (label, spurious attribute) cells; for Colored MNIST, (digit, color): 100 cells.
  A cell is *matched* when the color is the digit's own color (the shortcut helps) and *mismatched*
  otherwise (the shortcut hurts).
- **WGA** = worst-group test accuracy (the lowest cell); **acc** = overall test accuracy. The test set
  has every color equally often, so **acc is LfF's "unbiased accuracy"**.
- **matched / mismatched acc** = mean accuracy over matched / mismatched cells. Mismatched acc is LfF's
  **"bias-conflicting accuracy"**. A gain is only clean if matched accuracy does not collapse.
- **family**: `track1_method` / `track2_method` (our methods), `track2_baseline` (published Track 2
  baselines), `all_tracks_reference` (JTT, shown in both tracks).
- **supervision**: `label_free` (no group labels anywhere), `control` (random), `group_labels_for_selection`
  (group labels only to pick hyperparameters/epoch: official AFR), `group_labels_reference` (DFR, JTT:
  reference rows), `concept_labels_oracle` (LEACE with color labels).
- **Track 1 units**: conv1 channels, conv2 channels and hidden neurons. The main rows rank units from all
  layers together (one global list); `method@layer` rows prune inside one layer only, and
  `random@layer` is the matching control. "units per layer" shows where each method prunes.
- **rule**: how the edit size (Track 1: units pruned k; Track 2: projection rank) or the
  hyperparameters were chosen. All choices use the *stop* half of calibration only.
- **best on test** columns pick the k / rank with the best *test* WGA. They use test group labels, so
  they are upper-bound references, never a method.
- **Paired CI**: difference in WGA (percentage points) vs. the unedited model or vs. the random
  control with the same rule, paired by seed. A CI that excludes 0 is a reliable difference.
"""


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------

def _load(paths: Iterable[Path]) -> List[dict]:
    runs = []
    for p in sorted(paths):
        with open(p, encoding="utf-8") as f:
            d = json.load(f)
        d["_path"] = str(p)
        runs.append(d)
    return runs


def load_runs(runs_dir: str) -> Dict[str, object]:
    root = Path(runs_dir)
    stop = _load(root.rglob("stop_seed*.json"))
    jtt = _load(root.rglob("jtt_seed*.json"))
    track2: Dict[str, List[dict]] = defaultdict(list)
    for d in _load(root.rglob("track2_seed*.json")):
        s = d.get("settings", {})
        variant = ("center" if s.get("center") else "plain") + (" + bias refit" if s.get("recalibrate") else "")
        track2[variant].append(d)
    return {"stop": stop, "track2": dict(track2), "jtt": jtt}


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------

def _pct(xs: Sequence[float]) -> str:
    a = np.asarray(xs, dtype=float) * 100
    if len(a) == 0:
        return "-"
    return f"{a.mean():.1f} ± {a.std(ddof=1):.1f}" if len(a) > 1 else f"{a.mean():.1f}"


def _num(xs: Sequence[float]) -> str:
    a = np.asarray(xs, dtype=float)
    return f"{a.mean():.1f} ± {a.std(ddof=1):.1f}" if len(a) > 1 else f"{a.mean():.1f}"


def _group_accs(row: dict) -> List[float]:
    """[matched acc, mismatched acc]: mean accuracy over matched / mismatched (label, attribute) cells."""
    matched, mismatched = [], []
    for g, acc in row.get("group_accs", {}).items():
        g = int(g)
        (matched if g // _N_ATTR == g % _N_ATTR else mismatched).append(acc)
    mean = lambda xs: float(np.mean(xs)) if xs else float("nan")
    return [mean(matched), mean(mismatched)]


def _group_cells(rows: Sequence[dict]) -> List[str]:
    g = np.array([_group_accs(r) for r in rows], dtype=float) * 100
    return [f"{v:.1f}" for v in np.nanmean(g, axis=0)]


def _table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def _paired(a: Dict[int, float], b: Dict[int, float]) -> str:
    seeds = sorted(set(a) & set(b))
    if len(seeds) < 2:
        return "n/a (need 2+ shared seeds)"
    d, lo, hi = paired_bootstrap_ci(np.array([a[s] for s in seeds]), np.array([b[s] for s in seeds]))
    flag = " *" if (lo > 0 or hi < 0) else ""
    return f"{100 * d:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]{flag}"


def _layer_mix(dicts: Sequence[dict]) -> str:
    """Mean units pruned per layer, e.g. 'conv1 2.0 / conv2 5.5 / hidden 8.5' ('-' if not logged)."""
    dicts = [d for d in dicts if d]
    if not dicts:
        return "-"
    layers = list(dicts[0])
    return " / ".join(f"{layer} {np.mean([d.get(layer, 0) for d in dicts]):.1f}" for layer in layers)


def _by_seed(rows: Sequence[dict], key: str = "wga") -> Dict[int, float]:
    return {int(r["seed"]): float(r[key]) for r in rows}


# --------------------------------------------------------------------------
# Sections
# --------------------------------------------------------------------------

def consistency_section(data: Dict[str, object]) -> Tuple[str, List[str]]:
    all_runs = list(data["stop"]) + [d for v in data["track2"].values() for d in v] + list(data["jtt"])
    warnings: List[str] = []
    machines = defaultdict(list)
    fingerprints: Dict[int, set] = defaultdict(set)
    settings = defaultdict(list)
    no_env = 0
    for d in all_runs:
        env = d.get("env")
        if env:   # older logs have no machine info; they are counted, not compared
            machines[(env.get("device_name", "unknown"), env.get("torch", "unknown"))].append(d["_path"])
        else:
            no_env += 1
        fp = (d.get("data") or {}).get("fingerprint")
        if fp:
            fingerprints[int(d["seed"])].add(fp)
        dd = d.get("data") or {}
        settings[(dd.get("dataset"), dd.get("train_corr"), dd.get("severity"), dd.get("noise_std"),
                  dd.get("cal_size"))].append(d["_path"])

    if len(machines) > 1:
        warnings.append("Runs come from more than one machine / PyTorch version: "
                        + "; ".join(f"{m[0]} (torch {m[1]}): {len(p)} files" for m, p in machines.items())
                        + ". Commands that share the ERM model (stop, track2) should come from one machine.")
    bad = {s: f for s, f in fingerprints.items() if len(f) > 1}
    if bad:
        warnings.append(f"Different data for the same seed across files (seeds {sorted(bad)}): runs are not comparable.")
    if len(settings) > 1:
        warnings.append("Runs use different data settings (train_corr, noise_std, cal_size): "
                        + ", ".join(str(k) for k in settings))
    groups_by_cmd = [("stop", data["stop"]), ("jtt", data["jtt"])] + [(f"track2 ({v})", r) for v, r in data["track2"].items()]
    for cmd, runs in groups_by_cmd:
        seen = defaultdict(list)
        for d in runs:
            seen[int(d["seed"])].append(d["_path"])
        dups = {s: p for s, p in seen.items() if len(p) > 1}
        if dups:
            warnings.append(f"{cmd}: the same seed appears in several files ({'; '.join(f'seed {s}: {p}' for s, p in dups.items())}). "
                            "Point --runs-dir at one experiment's folder so each seed is counted once.")
    missing_fp = sum(1 for d in all_runs if not (d.get("data") or {}).get("fingerprint"))

    lines = ["## 0. Consistency checks", ""]
    lines.append(_table(["what", "value"], [
        ["Track 1 seeds", ", ".join(str(d["seed"]) for d in data["stop"]) or "-"],
        *[[f"Track 2 seeds ({v})", ", ".join(str(d["seed"]) for d in runs)] for v, runs in data["track2"].items()],
        ["JTT seeds", ", ".join(str(d["seed"]) for d in data["jtt"]) or "-"],
        ["machines (device, torch)", "; ".join(f"{m[0]}, torch {m[1]}" for m in machines) or "-"],
        ["files without machine info (older runs)", str(no_env)],
        ["data settings (dataset, train_corr, severity, noise_std, cal_size)", "; ".join(str(k) for k in settings) or "-"],
        ["files without a data fingerprint (older runs)", str(missing_fp)],
    ]))
    lines.append("")
    lines += [f"> **Warning:** {w}" for w in warnings] or ["All checks passed."]
    return "\n".join(lines) + "\n", warnings


def erm_section(data: Dict[str, object]) -> str:
    rows = []
    for name, runs in [("Track 1 runs", data["stop"])] + [(f"Track 2 runs ({v})", r) for v, r in data["track2"].items()]:
        if not runs:
            continue
        base = [dict(d["baseline"], seed=d["seed"]) for d in runs]
        rows.append([name, len(base), _pct([b["overall_acc"] for b in base]), _pct([b["wga"] for b in base]),
                     *_group_cells(base)])
    if not rows:
        return ""
    out = "## 1. Unedited ERM model and SAE health\n\n" + _table(
        ["runs", "seeds", "test acc %", "test WGA %", *GROUP_COLS], rows) + "\n"

    sae_rows = []
    for name, runs in [("Track 1 runs", data["stop"])] + [(f"Track 2 runs ({v})", r) for v, r in data["track2"].items()]:
        infos = [d.get("sae_info", {}) for d in runs if d.get("sae_info", {}).get("health")]
        if not infos:
            continue
        h = [i["health"] for i in infos]
        sae_rows.append([name, ", ".join(sorted({i.get("recipe", "?") for i in infos})),
                         _num([i.get("n_train_activations", float("nan")) for i in infos]),
                         _num([x["alive_latents"] for x in h]), _pct([x["dead_fraction"] for x in h]),
                         f"{np.mean([x['fve'] for x in h]):.3f}"])
    if sae_rows:
        out += ("\n**SAE health** (on its training activations; dead = never fires; FVE = fraction of "
                "variance explained)\n\n" + _table(
                    ["runs", "recipe", "train activations", "alive latents", "dead %", "FVE"], sae_rows) + "\n")
    return out


def _jtt_rows(data) -> List[dict]:
    return [dict(r, seed=d["seed"]) for d in data["jtt"] for r in d["results"]]


def track1_section(data: Dict[str, object], csv_rows: List[dict]) -> str:
    runs = data["stop"]
    if not runs:
        return ""
    base = _by_seed([dict(d["baseline"], seed=d["seed"]) for d in runs])
    methods = [m["method"] for m in runs[0]["methods"]]
    out = ["## 2. Track 1: neuron pruning", ""]

    # Fixed budgets from the per-method test sweep
    rows = []
    for name in methods:
        sweeps = [next(m for m in d["methods"] if m["method"] == name) for d in runs]
        cells = []
        for k in TRACK1_BUDGETS:
            vals = [next((s["wga"] for s in sw["test_sweep"] if s["k"] == k), np.nan) for sw in sweeps]
            cells.append(_pct(vals) if not np.isnan(vals).any() else "-")
        rows.append([name, *cells, _num([sw["oracle_k"] for sw in sweeps]), _pct([sw["oracle_wga"] for sw in sweeps])])
    out += ["**Test WGA % at fixed budgets k (units pruned)**", "",
            _table(["method", *[f"k={k}" for k in TRACK1_BUDGETS], "best k on test (ref)", "WGA at best k (ref)"], rows), ""]

    mix_rows = []
    for name in methods:
        sweeps = [next(m for m in d["methods"] if m["method"] == name) for d in runs]
        if len(sweeps[0].get("layers", ["hidden"])) < 2:
            continue
        cells = [_layer_mix([next((s.get("pruned_per_layer") for s in sw["test_sweep"] if s["k"] == k), None)
                             for sw in sweeps]) for k in TRACK1_BUDGETS]
        mix_rows.append([name, *cells])
    if mix_rows:
        out += ["**Where the global ranking prunes from** (mean units per layer at each fixed k; "
                "if one layer supplies nearly all units, the method is effectively single-layer)", "",
                _table(["method", *[f"k={k}" for k in TRACK1_BUDGETS]], mix_rows), ""]

    # Stopping rules + JTT reference
    res = defaultdict(list)
    for d in runs:
        for r in d["results"]:
            res[(r["method"], r["rule"])].append(dict(r, seed=d["seed"]))
    rows, ci_rows = [], []
    for (name, rule), rr in res.items():
        fired = sum(1 for r in rr if r.get("rule_fired"))
        is_control = name.split("@")[0] == "random"
        family = "track1_control" if is_control else "track1_method"
        rows.append([family, name, rule, _num([r["stopped_k"] for r in rr]),
                     _layer_mix([r.get("pruned_per_layer") for r in rr]), _pct([r["overall_acc"] for r in rr]),
                     _pct([r["wga"] for r in rr]), *_group_cells(rr), f"{fired}/{len(rr)}"])
        for r in rr:
            csv_rows.append(_csv_row("track1", family, "control" if is_control else "label_free",
                                     name, rule, r, r["stopped_k"], runs))
        if not is_control:
            # compare against random pruning over the SAME units: global vs global, @layer vs @layer
            scope = name[name.index("@"):] if "@" in name else ""
            rand = res.get((f"random{scope}", rule), [])
            ci_rows.append([name, rule, _paired(_by_seed(rr), base), _paired(_by_seed(rr), _by_seed(rand)) if rand else "-"])
    jr = _jtt_rows(data)
    if jr:
        rows.append(["all_tracks_reference", "jtt", jr[0]["rule"], "-", "-", _pct([r["overall_acc"] for r in jr]),
                     _pct([r["wga"] for r in jr]), *_group_cells(jr), "-"])
        ci_rows.append(["jtt", jr[0]["rule"], _paired(_by_seed(jr), base), "-"])
    out += ["**Label-free stopping rules: test metrics at the k each rule chose** "
            "(JTT shown as the all-tracks reference)", "",
            _table(["family", "method", "rule", "k chosen", "units per layer", "test acc %", "test WGA %",
                    *GROUP_COLS, "rule fired"], rows), "",
            "**Paired WGA difference, points (95% CI; * = excludes 0)**", "",
            _table(["method", "rule", "vs unedited", "vs random (same rule, same units)"], ci_rows), ""]
    return "\n".join(out)


def track2_section(variant: str, runs: List[dict], data: Dict[str, object], csv_rows: List[dict], idx: int) -> str:
    base = _by_seed([dict(d["baseline"], seed=d["seed"]) for d in runs])
    out = [f"## 3.{idx} Track 2: direction projection ({variant})", ""]

    # Rank sweep for the projection methods
    methods = [m["method"] for m in runs[0]["methods"] if "test_sweep" in m]
    max_rank = runs[0]["settings"].get("max_rank", 8)
    rows = []
    for name in methods:
        sws = [next(m for m in d["methods"] if m["method"] == name) for d in runs]
        cells = []
        for r in range(max_rank + 1):
            vals = [next((s["wga"] for s in sw["test_sweep"] if s["rank"] == r), np.nan) for sw in sws]
            cells.append(_pct(vals) if not np.isnan(vals).any() else "-")
        rows.append([name, *cells, _num([sw["oracle_rank"] for sw in sws]), _pct([sw["oracle_wga"] for sw in sws])])
    if rows:
        out += ["**Test WGA % by projection rank** (rank 0 = unedited)", "",
                _table(["method", *[f"r={r}" for r in range(max_rank + 1)], "best rank on test (ref)", "WGA (ref)"], rows), ""]

    # Every row: methods, baselines, JTT
    res = defaultdict(list)
    for d in runs:
        for r in d["results"]:
            res[(r["method"], r["rule"])].append(dict(r, seed=d["seed"]))
    jr = _jtt_rows(data)
    rows, ci_rows = [], []
    # our methods first, then published baselines (stable within each family)
    order = sorted(res.items(), key=lambda kv: 0 if kv[1][0].get("family", "track2_method") == "track2_method" else 1)
    for (name, rule), rr in order:
        family = rr[0].get("family", "track2_method")
        supervision = rr[0].get("supervision", "control" if name == "random" else "label_free")
        ranks = [r.get("rank") for r in rr]
        size = _num(ranks) if family == "track2_method" and None not in ranks else "-"
        rows.append([family, supervision, name, rule, size, _pct([r["overall_acc"] for r in rr]),
                     _pct([r["wga"] for r in rr]), *_group_cells(rr)])
        for r in rr:
            csv_rows.append(_csv_row(f"track2 ({variant})", family, supervision, name, rule, r, r.get("rank"), runs))
        if name != "random":
            rand = res.get(("random", rule), [])
            ci_rows.append([name, rule, _paired(_by_seed(rr), base), _paired(_by_seed(rr), _by_seed(rand)) if rand else "-"])
    if jr:
        rows.append(["all_tracks_reference", jr[0].get("supervision", "group_labels_reference"), "jtt", jr[0]["rule"], "-",
                     _pct([r["overall_acc"] for r in jr]), _pct([r["wga"] for r in jr]), *_group_cells(jr)])
        ci_rows.append(["jtt", jr[0]["rule"], _paired(_by_seed(jr), base), "-"])
    # Pseudo-group quality for the label-free grouping methods (diagnostic; compares to TRUE groups)
    gq_rows = []
    for (name, rule), rr in order:
        qs = [r["grouping_quality"]["stop"] for r in rr if r.get("grouping_quality")]
        if qs:
            gq_rows.append([name, len(qs), _num([q["n_true_conflicting"] for q in qs]),
                            _num([q["n_pred_conflicting"] for q in qs]), _pct([q["precision"] for q in qs]),
                            _pct([q["recall"] for q in qs]), _pct([q["f1"] for q in qs])])
    if gq_rows:
        out += ["**Pseudo-group quality on the stop half** (inferred aligned/conflicting vs the TRUE split; "
                "diagnostic only, never used for fitting or selection)", "",
                _table(["method", "seeds", "true conflicting", "predicted conflicting", "precision %",
                        "recall %", "F1 %"], gq_rows), ""]
    out += ["**All rows: our methods, published baselines, references** (rank = projection rank chosen)", "",
            _table(["family", "supervision", "method", "rule / selection", "rank", "test acc %", "test WGA %", *GROUP_COLS], rows), "",
            "**Paired WGA difference, points (95% CI; * = excludes 0)**", "",
            _table(["method", "rule / selection", "vs unedited", "vs random (same rule)"], ci_rows), ""]
    return "\n".join(out)


def _csv_row(track, family, supervision, method, rule, r, size, runs) -> dict:
    run = next((d for d in runs if d["seed"] == r["seed"]), {})
    env = run.get("env") or {}
    g = _group_accs(r)
    return {"track": track, "family": family, "supervision": supervision, "method": method, "rule": rule,
            "seed": r["seed"], "k_or_rank": size, "test_acc": r["overall_acc"], "test_wga": r["wga"],
            "matched_acc": g[0], "mismatched_acc": g[1],
            "device": env.get("device_name", run.get("device", "")), "torch": env.get("torch", "")}


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------

def summarize(runs_dir: str = "./runs", out: Optional[str] = None, csv_out: Optional[str] = None) -> str:
    """Build the report, write Markdown (+ CSV of every row) and return the Markdown text."""
    global _N_ATTR
    data = load_runs(runs_dir)
    if not data["stop"] and not data["track2"] and not data["jtt"]:
        raise FileNotFoundError(f"No stop_seed*/track2_seed*/jtt_seed* JSON files under {runs_dir!r}")
    first = (data["stop"] or [r for v in data["track2"].values() for r in v] or data["jtt"])[0]
    _N_ATTR = int((first.get("data") or {}).get("n_attr", 10))
    csv_rows: List[dict] = []
    consistency, _ = consistency_section(data)
    parts = ["# Phase 1 results summary", f"Source: `{runs_dir}`", HOW_TO_READ, consistency,
             erm_section(data), track1_section(data, csv_rows)]
    for i, (variant, runs) in enumerate(sorted(data["track2"].items()), start=1):
        parts.append(track2_section(variant, runs, data, csv_rows, i))
    report = "\n\n".join(p.strip("\n") for p in parts if p) + "\n"

    out_path = Path(out) if out else Path(runs_dir) / "summary.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(report, encoding="utf-8")
    csv_path = Path(csv_out) if csv_out else out_path.with_name(out_path.stem + "_rows.csv")
    if csv_rows:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(csv_rows[0]))
            w.writeheader()
            w.writerows(csv_rows)
    return report
