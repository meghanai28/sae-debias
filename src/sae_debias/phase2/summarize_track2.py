"""Summarize Phase 2 Track 2 runs (track2_seed*_recal.json, one per seed) into a report.

  python -m sae_debias.phase2.summarize_track2                 # finds the 0.995 run folder itself
  python -m sae_debias.phase2.summarize_track2 --runs-dir <folder with track2_seed*.json>

Writes into <runs folder>/summary_track2/:
  summary_track2.md             tables (mean ± SD over seeds, like Phase 1) + paired 95% CIs
  summary_track2_rows.csv       one row per (seed, method, rule/rank) for your own plots
  figT1_wga_vs_rank.png         WGA as more directions are projected out, per direction finder
  figT2_cue_gap_vs_rank.png     mean cue gap as more directions are projected out
  figT3_leace_per_cue.png       each cue's gap: ERM vs LEACE on that cue vs LEACE on all cues

Reads JSON only, so it runs on any branch and needs no GPU.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import typer

from sae_debias.core.protocol import paired_bootstrap_ci

FINDERS = ["sae", "mistake_pca", "mean_diff", "random"]
LABELS = {"sae": "SAE projection", "mistake_pca": "Mistake-PCA", "mean_diff": "Mean-difference",
          "random": "Random projection", "afr": "AFR (group labels for selection)",
          "afr_label_free": "Label-free AFR", "neurontune": "NeuronTune",
          "dfr": "DFR (group-supervised reference)", "leace_oracle": "LEACE, all cues (concept oracle)"}
COLORS = {"sae": "#257de0", "mistake_pca": "#f47230", "mean_diff": "#00b894", "random": "#6b6b6b"}
INK, INK2, GRID = "#1f1f1f", "#5c5c5c", "#e6e6e6"
RANKS = (1, 2, 4, 8)
MAIN_RULE = "loss_plateau"      # Phase 1's headline Track 2 table uses calibration-loss stopping

app = typer.Typer(help="Summarize Phase 2 Track 2 runs")


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------

def mean_gap(gaps) -> float:
    vals = [g for g in (gaps or {}).values() if g is not None]
    return float(np.mean(vals)) if vals else float("nan")


def sd(values, scale=100.0) -> str:
    v = np.asarray([x for x in values if x is not None], dtype=float)
    if len(v) == 0:
        return "n/a"
    s = v.std(ddof=1) * scale if len(v) > 1 else 0.0
    return f"{v.mean() * scale:.1f} ± {s:.1f}"


def ci(diff_triplet, scale=100.0) -> str:
    m, lo, hi = diff_triplet
    return f"{m * scale:+.1f} [{lo * scale:.1f}, {hi * scale:.1f}]"


def paired(a, b):
    return paired_bootstrap_ci(np.asarray(a, dtype=float), np.asarray(b, dtype=float))


def load_runs(folder: Path, pattern: str) -> list[dict]:
    files = sorted(folder.glob(pattern))
    if not files:
        raise FileNotFoundError(f"no {pattern} in {folder}")
    runs = [json.loads(f.read_text()) for f in files]
    seeds = [r["seed"] for r in runs]
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"several files per seed {seeds} ({[f.name for f in files]}); "
                         "narrow --pattern, e.g. 'track2_seed*_recal.json'")
    runs.sort(key=lambda r: r["seed"])
    return runs


def result(run, method, rule=None):
    for r in run["results"]:
        if r["method"] == method and (rule is None or r["rule"] == rule):
            return r
    return None


def sweep_row(run, method, rank):
    s = next((m for m in run["methods"] if m["method"] == method), None)
    if s is None:
        return None
    return next((row for row in s.get("test_sweep") or [] if row["rank"] == rank), None)


def all_have(runs, fn):
    return all(fn(r) is not None for r in runs)


# ----------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------

def _style(ax, title, ylabel, xlabel=None):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_title(title, color=INK, fontsize=11, loc="left")
    ax.set_ylabel(ylabel, color=INK2, fontsize=9)
    if xlabel:
        ax.set_xlabel(xlabel, color=INK2, fontsize=9)


def _rank_lines(runs, value_fn, ax):
    for meth in FINDERS:
        ranks = [k for k in range(0, 9) if all_have(runs, lambda r, k=k: sweep_row(r, meth, k))]
        if len(ranks) < 2:
            continue
        vals = np.array([[value_fn(sweep_row(r, meth, k)) for r in runs] for k in ranks]) * 100
        m = vals.mean(1)
        s = vals.std(1, ddof=1) if len(runs) > 1 else np.zeros_like(m)
        ax.fill_between(ranks, m - s, m + s, color=COLORS[meth], alpha=0.12, linewidth=0)
        ax.plot(ranks, m, color=COLORS[meth], linewidth=2, marker="o", markersize=4, label=LABELS[meth],
                linestyle="--" if meth == "random" else "-")


def make_figures(runs, cues, out: Path):
    import matplotlib.pyplot as plt

    for name, fn, title, ylabel in [
        ("figT1_wga_vs_rank.png", lambda row: row["wga"], "WGA as directions are projected out", "WGA (%)"),
        ("figT2_cue_gap_vs_rank.png", lambda row: mean_gap(row["cue_gaps"]),
         "Mean cue gap as directions are projected out (lower = less shortcut reliance)", "mean cue gap (pts)"),
    ]:
        fig, ax = plt.subplots(figsize=(7, 3.8), dpi=200)
        _rank_lines(runs, fn, ax)
        _style(ax, title, ylabel, "rank (directions removed)")
        ax.legend(frameon=False, fontsize=8, ncol=2)
        fig.tight_layout(rect=(0, 0.04, 1, 1))
        fig.text(0.99, 0.01, f"mean ± SD over {len(runs)} seeds; recalibrated", ha="right", va="bottom",
                 fontsize=8, color=INK2)
        fig.savefig(out / name)
        plt.close(fig)

    # LEACE per cue: ERM gap vs LEACE on that cue vs LEACE on all cues.
    series = [("Unedited ERM", lambda r, c: r["baseline_cues"]["cue_gaps"][c], "#6b6b6b"),
              ("LEACE on this cue", lambda r, c: result(r, f"leace@{c}")["cue_gaps"][c], "#257de0"),
              ("LEACE on all cues", lambda r, c: result(r, "leace_oracle")["cue_gaps"][c], "#f47230")]
    if not all_have(runs, lambda r: result(r, "leace_oracle")):
        return
    fig, ax = plt.subplots(figsize=(7.5, 3.8), dpi=200)
    x = np.arange(len(cues))
    w = 0.26
    for i, (label, fn, color) in enumerate(series):
        try:
            vals = np.array([[fn(r, c) for r in runs] for c in cues]) * 100
        except (TypeError, KeyError):
            continue
        m = vals.mean(1)
        s = vals.std(1, ddof=1) if len(runs) > 1 else np.zeros_like(m)
        ax.bar(x + (i - 1) * w, m, width=w, color=color, edgecolor="white", linewidth=1.5, label=label)
        ax.errorbar(x + (i - 1) * w, m, yerr=s, fmt="none", ecolor=INK, elinewidth=1, capsize=2)
    ax.axhline(0, color=INK2, linewidth=0.8)
    ax.set_xticks(x, cues)
    _style(ax, "Cue gap after LEACE erasure (lower = shortcut removed)", "cue gap (pts), mean ± SD")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "figT3_leace_per_cue.png")
    plt.close(fig)


# ----------------------------------------------------------------------------
# Report
# ----------------------------------------------------------------------------

def summarize_track2(runs_dir: str, pattern: str = "track2_seed*_recal.json", out: str | None = None) -> str:
    folder = Path(runs_dir)
    runs = load_runs(folder, pattern)
    out_dir = Path(out) if out else folder / "summary_track2"
    out_dir.mkdir(parents=True, exist_ok=True)
    cues = list(runs[0]["baseline_cues"]["cue_gaps"])
    seeds = [r["seed"] for r in runs]
    st = runs[0]["settings"]
    L: list[str] = []

    base_w = [r["baseline"]["wga"] for r in runs]
    base_g = [mean_gap(r["baseline_cues"]["cue_gaps"]) for r in runs]
    base_c = [r["baseline_cues"]["clean_acc"] for r in runs]
    base_o = [r["baseline"]["overall_acc"] for r in runs]

    L += [f"# Phase 2 Track 2 summary: direction projection and baselines ({len(runs)} seeds)", "",
          f"Seeds {seeds}; train correlation {runs[0]['data']['train_corr']}; recalibrate={st.get('recalibrate')}; "
          f"center={st.get('center')}; max rank {st.get('max_rank')}; SAE rule {st.get('sae_rule')}.",
          "Tables: mean ± standard deviation across seeds (Phase 1 format). Bracketed values: paired 95% "
          "bootstrap CI of a difference; an interval that excludes 0 is a reliable difference.",
          "Cue gap = aligned − conflicting test accuracy for that cue type (0 = cue ignored; lower after an "
          "edit = shortcut weakened, if clean accuracy holds).", ""]

    # 1. Main comparison under loss-plateau stopping + baselines.
    L += [f"## 1. Main comparison (projection rank chosen by `{MAIN_RULE}`; baselines as configured)", "",
          "| Method | Overall acc (%) | WGA (%) | Clean acc (%) | Mean cue gap (pts) | Rank chosen |",
          "|---|---|---|---|---|---|",
          f"| Unedited ERM | {sd(base_o)} | {sd(base_w)} | {sd(base_c)} | {sd(base_g)} | 0 |"]
    csv_rows = []
    rows = [(m, MAIN_RULE) for m in FINDERS] + [(m, None) for m in
                                                ["afr", "afr_label_free", "neurontune", "dfr", "leace_oracle"]]
    for meth, rule in rows:
        if not all_have(runs, lambda r: result(r, meth, rule)):
            continue
        res = [result(r, meth, rule) for r in runs]
        L.append(f"| {LABELS.get(meth, meth)} | {sd([x['overall_acc'] for x in res])} | {sd([x['wga'] for x in res])} "
                 f"| {sd([x['clean_acc'] for x in res])} | {sd([mean_gap(x['cue_gaps']) for x in res])} "
                 f"| {np.mean([x['rank'] for x in res]):.2f} |")
    L.append("")

    # 2. Every stopping rule for the projection methods.
    L += ["## 2. Label-free stopping rules (mean WGA %, mean rank chosen in brackets)", "",
          "| Method | " + " | ".join(st["rules"]) + " |", "|---|" + "---|" * len(st["rules"])]
    for meth in FINDERS:
        cells = []
        for rule in st["rules"]:
            if not all_have(runs, lambda r: result(r, meth, rule)):
                cells.append("n/a")
                continue
            res = [result(r, meth, rule) for r in runs]
            cells.append(f"{100 * np.mean([x['wga'] for x in res]):.1f} (r {np.mean([x['rank'] for x in res]):.1f})")
        L.append(f"| {LABELS[meth]} | " + " | ".join(cells) + " |")
    L.append("")

    # 3. Fixed-rank sweep.
    L += ["## 3. Fixed-rank projection sweep (every seed projects out exactly k directions)", ""]
    for title, fn in [("WGA (%)", lambda row: row["wga"]),
                      ("Mean cue gap (pts)", lambda row: mean_gap(row["cue_gaps"])),
                      ("Clean acc (%)", lambda row: row["clean_acc"])]:
        L += [f"**{title}, mean ± SD**", "",
              "| Method | " + " | ".join(f"Rank {k}" for k in RANKS) + " |", "|---|" + "---|" * len(RANKS)]
        for meth in FINDERS:
            cells = [sd([fn(sweep_row(r, meth, k)) for r in runs]) if all_have(runs, lambda r, k=k: sweep_row(r, meth, k))
                     else "—" for k in RANKS]
            L.append(f"| {LABELS[meth]} | " + " | ".join(cells) + " |")
        L.append("")
    L += ["![WGA vs rank](figT1_wga_vs_rank.png)", "", "![Cue gap vs rank](figT2_cue_gap_vs_rank.png)", ""]

    # 4. LEACE per cue.
    if all_have(runs, lambda r: result(r, "leace_oracle")):
        L += ["## 4. LEACE (concept oracle): which shortcuts are linearly erasable?", "",
              "Cue gap per cue type (pts, mean ± SD). Diagonal of the `leace@<cue>` rows = the cue that row erases.", "",
              "| Edit | " + " | ".join(cues) + " | WGA (%) | Clean acc (%) |", "|---|" + "---|" * (len(cues) + 2),
              "| Unedited ERM | " + " | ".join(sd([r["baseline_cues"]["cue_gaps"][c] for r in runs]) for c in cues)
              + f" | {sd(base_w)} | {sd(base_c)} |"]
        for meth in ["leace_oracle"] + [f"leace@{c}" for c in cues]:
            if not all_have(runs, lambda r: result(r, meth)):
                continue
            res = [result(r, meth) for r in runs]
            cells = []
            for c in cues:
                txt = sd([x["cue_gaps"][c] for x in res])
                cells.append(f"**{txt}**" if meth == f"leace@{c}" else txt)
            label = "LEACE, all cues" if meth == "leace_oracle" else meth
            L.append(f"| {label} | " + " | ".join(cells) + f" | {sd([x['wga'] for x in res])} "
                     f"| {sd([x['clean_acc'] for x in res])} |")
        L += ["", "![LEACE per cue](figT3_leace_per_cue.png)", ""]

    # 5. Paired comparisons.
    if len(runs) > 1:
        L += ["## 5. Paired comparisons (difference, 95% paired bootstrap CI over seeds)", "",
              "| Comparison | WGA diff (pts) | Mean cue gap diff (pts) | Clean acc diff (pts) |", "|---|---|---|---|"]

        def add(label, a_res, b_res):
            L.append(f"| {label} | {ci(paired([x['wga'] for x in a_res], [x['wga'] for x in b_res]))} "
                     f"| {ci(paired([mean_gap(x['cue_gaps']) for x in a_res], [mean_gap(x['cue_gaps']) for x in b_res]))} "
                     f"| {ci(paired([x['clean_acc'] for x in a_res], [x['clean_acc'] for x in b_res]))} |")

        base_res = [{"wga": r["baseline"]["wga"], "cue_gaps": r["baseline_cues"]["cue_gaps"],
                     "clean_acc": r["baseline_cues"]["clean_acc"]} for r in runs]
        if all_have(runs, lambda r: result(r, "sae", MAIN_RULE)) and all_have(runs, lambda r: result(r, "random", MAIN_RULE)):
            add(f"SAE − Random projection ({MAIN_RULE})",
                [result(r, "sae", MAIN_RULE) for r in runs], [result(r, "random", MAIN_RULE) for r in runs])
        for k in RANKS:
            if all_have(runs, lambda r: sweep_row(r, "sae", k)) and all_have(runs, lambda r: sweep_row(r, "random", k)):
                add(f"SAE − Random projection (fixed rank {k})",
                    [sweep_row(r, "sae", k) for r in runs], [sweep_row(r, "random", k) for r in runs])
        for meth in ["leace_oracle", "afr_label_free", "dfr"]:
            if all_have(runs, lambda r: result(r, meth)):
                add(f"{LABELS.get(meth, meth)} − ERM", [result(r, meth) for r in runs], base_res)
        L.append("")
        if all_have(runs, lambda r: result(r, "leace@tint")):
            L += ["Per-cue LEACE: change in the erased cue's own gap vs ERM (negative = that shortcut weakened):", "",
                  "| Edit | Own-cue gap change (pts) |", "|---|---|"]
            for c in cues:
                a = [result(r, f"leace@{c}")["cue_gaps"][c] for r in runs]
                b = [r["baseline_cues"]["cue_gaps"][c] for r in runs]
                L.append(f"| leace@{c} | {ci(paired(a, b))} |")
            L.append("")

    # CSV of everything.
    for r in runs:
        for x in r["results"]:
            csv_rows.append({"seed": r["seed"], "method": x["method"], "rule_or_selection": x["rule"], "rank": x["rank"],
                             "wga": x["wga"], "overall_acc": x["overall_acc"], "clean_acc": x["clean_acc"],
                             "mean_cue_gap": mean_gap(x["cue_gaps"]),
                             **{f"gap_{c}": (x["cue_gaps"] or {}).get(c) for c in cues}})
        for s in r["methods"]:
            for row in s.get("test_sweep") or []:
                csv_rows.append({"seed": r["seed"], "method": s["method"], "rule_or_selection": "fixed_rank_sweep",
                                 "rank": row["rank"], "wga": row["wga"], "overall_acc": row["overall_acc"],
                                 "clean_acc": row["clean_acc"], "mean_cue_gap": mean_gap(row["cue_gaps"]),
                                 **{f"gap_{c}": row["cue_gaps"].get(c) for c in cues}})
    with open(out_dir / "summary_track2_rows.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)

    try:
        make_figures(runs, cues, out_dir)
    except ImportError:
        L.append("_Figures skipped: `python -m pip install matplotlib` and rerun._")

    report = "\n".join(L)
    (out_dir / "summary_track2.md").write_text(report, encoding="utf-8")
    return report


@app.command()
def main(
    runs_dir: str = typer.Option("", help="Folder with track2_seed*.json (default: searched under --out-dir)"),
    pattern: str = typer.Option("track2_seed*_recal.json", help="Which files to read (one per seed)"),
    train_corr: float = typer.Option(0.995, help="Used to find the run folder when --runs-dir is not given"),
    out_dir: str = "./runs",
    out: str = typer.Option("", help="Output folder (default: <runs folder>/summary_track2)"),
) -> None:
    """Combine all Track 2 seeds into summary_track2.md, a CSV and 3 figures."""
    if runs_dir:
        folder = Path(runs_dir)
    else:
        hits = sorted({p.parent for p in Path(out_dir).rglob(pattern) if f"corr{train_corr}" in str(p)})
        if len(hits) != 1:
            raise typer.BadParameter(f"found {len(hits)} folders with {pattern} for corr {train_corr}: "
                                     f"{[str(h) for h in hits]}; pass --runs-dir")
        folder = hits[0]
    typer.echo(f"Reading {folder}")
    summarize_track2(str(folder), pattern, out or None)
    target = Path(out) if out else folder / "summary_track2"
    typer.echo(f"Saved {target}/summary_track2.md, summary_track2_rows.csv and figT1-figT3")


if __name__ == "__main__":
    app()