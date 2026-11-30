"""Summarize Phase 2 Track 1 runs (all stop_seed*.json in one folder) into a report.

Writes into OUT (default: <runs folder>/summary/):
  summary.md                 tables + plain-language findings, ready to paste into the report
  summary_rows.csv           one row per (seed, method, k) of the test sweep, for your own plots
  fig1_erm_cue_gaps.png      shortcut strength of each cue before any pruning
  fig2_cue_gaps_vs_k.png     each cue's gap as units are pruned, one panel per cue, per method
  fig3_wga_clean_vs_k.png    worst-group and clean accuracy as units are pruned
  fig4_mistake_mix.png       where the calibration mistakes come from (clean vs each cue)

All "±" values are 95% bootstrap intervals over seeds. Method comparisons (vs random) use the
paired bootstrap from core.protocol, pairing the two methods on the same seed.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from sae_debias.core.protocol import paired_bootstrap_ci

MAIN_METHODS = ["sae_guided", "oneshot_gradient", "iterative_gradient", "magnitude", "random"]
LABELS = {"sae_guided": "SAE-guided", "oneshot_gradient": "One-shot gradient",
          "iterative_gradient": "Iterative gradient", "magnitude": "Magnitude (L2)", "random": "Random"}
# Categorical palette (fixed order; validated reference palette from the dataviz guidelines).
COLORS = {"sae_guided": "#257de0", "oneshot_gradient": "#f47230", "iterative_gradient": "#00b894",
          "magnitude": "#f2a600", "random": "#6b6b6b"}
INK, INK2, GRID = "#1f1f1f", "#5c5c5c", "#e6e6e6"
TABLE_KS = (8, 16, 32, 64)


# ----------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------

def load_runs(runs_dir: Path) -> list[dict]:
    files = sorted(runs_dir.glob("stop_seed*.json"), key=lambda p: int(p.stem.replace("stop_seed", "")))
    if not files:
        raise FileNotFoundError(f"no stop_seed*.json files in {runs_dir}")
    runs = [json.loads(f.read_text()) for f in files]
    seeds = [r["seed"] for r in runs]
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"duplicate seeds: {seeds}")
    settings = {json.dumps({k: r["data"][k] for k in ("train_corr", "severity", "noise_std", "cues")})
                for r in runs}
    if len(settings) > 1:
        raise ValueError(f"runs use different dataset settings, don't mix them: {settings}")
    return runs


def mean_ci(values, n_boot: int = 10_000, seed: int = 0):
    """Mean and 95% bootstrap interval over seeds."""
    v = np.asarray([x for x in values if x is not None], dtype=float)
    if len(v) == 0:
        return float("nan"), float("nan"), float("nan")
    if len(v) == 1:
        return float(v[0]), float(v[0]), float(v[0])
    rng = np.random.default_rng(seed)
    boots = v[rng.integers(0, len(v), size=(n_boot, len(v)))].mean(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(v.mean()), float(lo), float(hi)


def fmt(m, lo, hi, scale=100.0, signed=False) -> str:
    if np.isnan(m):
        return "n/a"
    s = f"{m * scale:+.1f}" if signed else f"{m * scale:.1f}"
    return f"{s} [{lo * scale:.1f}, {hi * scale:.1f}]"


def mean_gap(gaps: dict) -> float:
    vals = [g for g in gaps.values() if g is not None]
    return float(np.mean(vals)) if vals else float("nan")


def sweep_table(runs, method: str) -> dict:
    """k -> list over seeds of sweep rows (only k present in every seed)."""
    per_seed = []
    for r in runs:
        m = next((s for s in r["methods"] if s["method"] == method), None)
        if m is None:
            return {}
        per_seed.append({row["k"]: row for row in m["test_sweep"]})
    common = sorted(set.intersection(*[set(d) for d in per_seed]))
    return {k: [d[k] for d in per_seed] for k in common}


# ----------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------

def _style(ax, title=None, ylabel=None, xlabel=None):
    ax.set_facecolor("white")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    if title:
        ax.set_title(title, color=INK, fontsize=11, loc="left")
    if ylabel:
        ax.set_ylabel(ylabel, color=INK2, fontsize=9)
    if xlabel:
        ax.set_xlabel(xlabel, color=INK2, fontsize=9)


def fig_erm_gaps(runs, cues, path):
    import matplotlib.pyplot as plt

    stats = [mean_ci([r["baseline_cues"]["cue_gaps"][c] for r in runs]) for c in cues]
    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=200)
    x = np.arange(len(cues))
    means = [100 * s[0] for s in stats]
    err = np.array([[100 * (s[0] - s[1]) for s in stats], [100 * (s[2] - s[0]) for s in stats]])
    ax.bar(x, means, width=0.55, color=COLORS["sae_guided"], edgecolor="white", linewidth=2)
    ax.errorbar(x, means, yerr=err, fmt="none", ecolor=INK, elinewidth=1.2, capsize=3)
    for xi, m, s in zip(x, means, stats):
        ax.text(xi, 100 * s[2] + 0.8, f"{m:.1f}", ha="center", va="bottom", fontsize=9, color=INK)
    ax.set_xticks(x, cues)
    clean = mean_ci([r["baseline_cues"]["clean_acc"] for r in runs])
    _style(ax, f"Shortcut strength before pruning (ERM, {len(runs)} seeds)",
           "cue gap (pts): aligned − conflicting acc")
    ax.text(0.99, 0.97, f"clean acc {100 * clean[0]:.1f}%", transform=ax.transAxes, ha="right", va="top",
            fontsize=9, color=INK2)
    ax.set_ylim(0, max(100 * s[2] for s in stats) * 1.25)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _method_lines(ax, runs, value_fn, methods):
    for meth in methods:
        tab = sweep_table(runs, meth)
        if not tab:
            continue
        ks = list(tab)
        stats = [mean_ci([value_fn(row) for row in tab[k]]) for k in ks]
        m = np.array([100 * s[0] for s in stats])
        lo = np.array([100 * s[1] for s in stats])
        hi = np.array([100 * s[2] for s in stats])
        ax.fill_between(ks, lo, hi, color=COLORS[meth], alpha=0.12, linewidth=0)
        ax.plot(ks, m, color=COLORS[meth], linewidth=2, label=LABELS[meth],
                linestyle="--" if meth == "random" else "-")


def fig_gaps_vs_k(runs, cues, path):
    import matplotlib.pyplot as plt

    panels = list(cues) + ["mean over cues"]
    ncols = 3
    nrows = int(np.ceil(len(panels) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(11, 3.3 * nrows), dpi=200, sharex=True)
    axes = np.atleast_1d(axes).ravel()
    for ax, name in zip(axes, panels):
        fn = (lambda row: mean_gap(row["cue_gaps"])) if name == "mean over cues" else \
             (lambda row, c=name: row["cue_gaps"][c])
        _method_lines(ax, runs, fn, MAIN_METHODS)
        ax.axhline(0, color=INK2, linewidth=0.8)
        last_row = list(axes).index(ax) >= len(axes) - ncols
        _style(ax, name, "cue gap (pts)", "units pruned (k)" if last_row else None)
        ax.tick_params(labelbottom=True)
    for ax in axes[len(panels):]:
        ax.set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle("Cue gap as units are pruned (lower = less shortcut reliance; mean ± 95% CI over seeds)",
                 y=0.985, fontsize=12, color=INK, x=0.01, ha="left")
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.01, 0.945), ncol=len(labels),
               frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(path)
    plt.close(fig)


def fig_wga_clean(runs, path):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), dpi=200, sharex=True)
    _method_lines(axes[0], runs, lambda row: row["wga"], MAIN_METHODS)
    _style(axes[0], "Worst-group accuracy (higher = better)", "WGA (%)", "units pruned (k)")
    _method_lines(axes[1], runs, lambda row: row["clean_acc"], MAIN_METHODS)
    _style(axes[1], "Clean-image accuracy (drop = damage to digit reading)", "clean acc (%)", "units pruned (k)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(path)
    plt.close(fig)


def fig_mistake_mix(runs, path):
    import matplotlib.pyplot as plt

    names = list(runs[0]["score_half_mistake_mix"])
    stats = [mean_ci([r["score_half_mistake_mix"][n] for r in runs]) for n in names]
    fig, ax = plt.subplots(figsize=(6.4, 3.4), dpi=200)
    x = np.arange(len(names))
    means = [s[0] for s in stats]
    err = np.array([[s[0] - s[1] for s in stats], [s[2] - s[0] for s in stats]])
    colors = [INK2 if n == "clean" else COLORS["sae_guided"] for n in names]
    ax.bar(x, means, width=0.55, color=colors, edgecolor="white", linewidth=2)
    ax.errorbar(x, means, yerr=err, fmt="none", ecolor=INK, elinewidth=1.2, capsize=3)
    for xi, m, s in zip(x, means, stats):
        ax.text(xi, s[2] + 0.3, f"{m:.1f}", ha="center", va="bottom", fontsize=9, color=INK)
    ax.set_xticks(x, names)
    ax.set_ylim(0, max(s[2] for s in stats) * 1.2)
    _style(ax, "Where the calibration mistakes come from (score half)",
           "mistakes per seed (mean ± 95% CI)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ----------------------------------------------------------------------------
# Report
# ----------------------------------------------------------------------------

def summarize(runs_dir: str, out: str | None = None) -> str:
    runs_dir = Path(runs_dir)
    runs = load_runs(runs_dir)
    out_dir = Path(out) if out else runs_dir / "summary"
    out_dir.mkdir(parents=True, exist_ok=True)
    cues = list(runs[0]["baseline_cues"]["cue_gaps"])
    seeds = [r["seed"] for r in runs]
    d0 = runs[0]["data"]
    L: list[str] = []

    L += [f"# Phase 2 Track 1 summary: {d0['name']}", "",
          f"Seeds: {seeds} ({len(runs)}). Train correlation {d0['train_corr']}, test {d0['test_corr']}, "
          f"color severity {d0['severity']}, pixel noise {d0['noise_std']}, cues {cues}.",
          "All ± values: mean [95% bootstrap interval over seeds], in percentage points.", "",
          "## How to read this",
          "- **Cue gap**: test accuracy on images whose cue matches the digit minus images whose cue "
          "points to another digit. 0 = the model ignores that cue. A method that removes a shortcut "
          "makes its gap *shrink*.",
          "- **Clean acc**: accuracy on images with no cue. A drop means the method damaged real "
          "digit reading.",
          "- **WGA**: worst of the 100 (digit, cue value) cells. Noisy with ~80 images per cell, so "
          "trust the cue gaps more.",
          "- **Oracle k** rows use test group labels and are a reference only.",
          "- A smaller gap only counts as \"shortcut removed\" if clean acc stays high. When a method "
          "wrecks the model (clean acc near 10% = chance), every gap also falls to ~0, which is "
          "damage, not debiasing.", ""]

    # ERM baseline
    L += ["## 1. ERM baseline (before pruning)", "",
          "| metric | mean [95% CI] |", "|---|---|"]
    L.append(f"| overall acc | {fmt(*mean_ci([r['baseline']['overall_acc'] for r in runs]))} |")
    L.append(f"| WGA | {fmt(*mean_ci([r['baseline']['wga'] for r in runs]))} |")
    L.append(f"| clean acc | {fmt(*mean_ci([r['baseline_cues']['clean_acc'] for r in runs]))} |")
    for c in cues:
        L.append(f"| gap: {c} | {fmt(*mean_ci([r['baseline_cues']['cue_gaps'][c] for r in runs]))} |")
    L += ["", "![ERM cue gaps](fig1_erm_cue_gaps.png)", ""]

    # Mistake mix
    names = list(runs[0]["score_half_mistake_mix"])
    tot = [sum(r["score_half_mistake_mix"].values()) for r in runs]
    clean_share = [r["score_half_mistake_mix"]["clean"] / t if t else 0 for r, t in zip(runs, tot)]
    L += ["## 2. Where the calibration mistakes come from", "",
          "Mistake-driven methods (SAE-guided, gradient) only see the model's mistakes on the score "
          "half of cal. If those mistakes are not caused by a shortcut, the methods have no shortcut "
          "signal to follow.", "",
          "| slice | mistakes per seed |", "|---|---|"]
    for n in names:
        L.append(f"| {n} | {fmt(*mean_ci([r['score_half_mistake_mix'][n] for r in runs]), scale=1)} |")
    L += ["", f"Share of mistakes on CLEAN images (no shortcut present): "
          f"**{fmt(*mean_ci(clean_share))}%** of {np.mean(tot):.0f} mistakes per seed.", "",
          "![Mistake mix](fig4_mistake_mix.png)", ""]

    # Sweep table
    L += ["## 3. Test sweep at fixed budgets (reference)", "",
          "Change vs the unedited model, same seed. Negative Δ mean gap = shortcuts weakened.", "",
          "| method | k | Δ WGA | Δ clean acc | Δ mean cue gap |", "|---|---|---|---|---|"]
    csv_rows = []
    for meth in [s["method"] for s in runs[0]["methods"]]:
        tab = sweep_table(runs, meth)
        for k, rows in tab.items():
            for r, row in zip(runs, rows):
                csv_rows.append({"seed": r["seed"], "method": meth, "k": k, "wga": row["wga"],
                                 "overall_acc": row["overall_acc"], "clean_acc": row["clean_acc"],
                                 "mean_cue_gap": mean_gap(row["cue_gaps"]),
                                 **{f"gap_{c}": row["cue_gaps"][c] for c in cues},
                                 **{f"pruned_{ly}": n for ly, n in row["pruned_per_layer"].items()}})
            if k not in TABLE_KS:
                continue
            dw = [row["wga"] - r["baseline"]["wga"] for r, row in zip(runs, rows)]
            dc = [row["clean_acc"] - r["baseline_cues"]["clean_acc"] for r, row in zip(runs, rows)]
            dg = [mean_gap(row["cue_gaps"]) - mean_gap(r["baseline_cues"]["cue_gaps"]) for r, row in zip(runs, rows)]
            L.append(f"| {meth} | {k} | {fmt(*mean_ci(dw), signed=True)} | {fmt(*mean_ci(dc), signed=True)} "
                     f"| {fmt(*mean_ci(dg), signed=True)} |")
    L += ["", "![Cue gaps vs k](fig2_cue_gaps_vs_k.png)", "", "![WGA and clean vs k](fig3_wga_clean_vs_k.png)", ""]

    # Paired comparisons vs random
    L += ["## 4. Does each method beat random? (paired over seeds)", "",
          "Difference (method − random) in the change of each metric at the same k, paired by seed. "
          "An interval that excludes 0 is a reliable difference.", "",
          "| method | k | WGA diff | mean-gap diff (negative = removes more shortcut) |", "|---|---|---|---|"]
    rand = sweep_table(runs, "random")
    for meth in [m for m in MAIN_METHODS if m != "random"]:
        tab = sweep_table(runs, meth)
        for k in TABLE_KS:
            if k not in tab or k not in rand:
                continue
            a_w = np.array([row["wga"] for row in tab[k]]); b_w = np.array([row["wga"] for row in rand[k]])
            a_g = np.array([mean_gap(row["cue_gaps"]) for row in tab[k]])
            b_g = np.array([mean_gap(row["cue_gaps"]) for row in rand[k]])
            if len(runs) > 1:
                w = paired_bootstrap_ci(a_w, b_w); g = paired_bootstrap_ci(a_g, b_g)
                L.append(f"| {meth} | {k} | {fmt(*w, signed=True)} | {fmt(*g, signed=True)} |")
    L.append("")

    # Stopping rules
    L += ["## 5. Label-free stopping rules", "",
          "Where each rule stopped (k), and the result on test, as change vs the unedited model.", "",
          "| method | rule | k chosen (mean, range) | Δ WGA | Δ clean acc | Δ mean cue gap |",
          "|---|---|---|---|---|---|"]
    keys = [(r["method"], r["rule"]) for r in runs[0]["results"]]
    for meth, rule in keys:
        res = [next(x for x in r["results"] if x["method"] == meth and x["rule"] == rule) for r in runs]
        ks = [x["stopped_k"] for x in res]
        dw = [x["wga"] - r["baseline"]["wga"] for r, x in zip(runs, res)]
        dc = [x["clean_acc"] - r["baseline_cues"]["clean_acc"] for r, x in zip(runs, res)]
        dg = [mean_gap(x["cue_gaps"]) - mean_gap(r["baseline_cues"]["cue_gaps"]) for r, x in zip(runs, res)]
        L.append(f"| {meth} | {rule} | {np.mean(ks):.1f} ({min(ks)}–{max(ks)}) | {fmt(*mean_ci(dw), signed=True)} "
                 f"| {fmt(*mean_ci(dc), signed=True)} | {fmt(*mean_ci(dg), signed=True)} |")
    L.append("")

    # Figures + CSV
    try:
        fig_erm_gaps(runs, cues, out_dir / "fig1_erm_cue_gaps.png")
        fig_gaps_vs_k(runs, cues, out_dir / "fig2_cue_gaps_vs_k.png")
        fig_wga_clean(runs, out_dir / "fig3_wga_clean_vs_k.png")
        fig_mistake_mix(runs, out_dir / "fig4_mistake_mix.png")
    except ImportError:
        L.append("_Figures skipped: install matplotlib (`python -m pip install matplotlib`) and rerun._")

    with open(out_dir / "summary_rows.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)
    report = "\n".join(L)
    (out_dir / "summary.md").write_text(report, encoding="utf-8")
    return report
