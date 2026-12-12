"""WGA vs. pruning budget k for the mistake-filter experiment (Phase 2, Track 1).

Plots random hidden-layer pruning and SAE-guided pruning with three mistake sets
(all = original, cue-only, confident-only), mean over seeds with a 95% bootstrap
band, plus a dotted line for the unedited model. By default only Random and SAE confident-only
get a 95% bootstrap band (the key comparison); use --bands all to draw every band.

Run from the repo root:
    python plot_mistake_filter.py
    python plot_mistake_filter.py --run-dir runs/phase2_k5_corr0.995_sev4_noise0.0 --out figs/
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

KS = [0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60, 64]

# (label, sub-folder, method name inside the JSON, color, marker, line style)
SERIES = [
    ("Random (hidden)",     "track1",                     "random@hidden", "#6B6B6B", "o", "--"),
    ("SAE: all mistakes",   "track1",                     "sae_guided",    "#2267C9", "s", "-"),
    ("SAE: cue-only",       "track1_filter-cue",          "sae_guided",    "#C2571A", "^", "-"),
    ("SAE: confident-only", "track1_filter-confident0.5", "sae_guided",    "#1A8F5C", "D", "-"),
]
# The filtered runs prune the hidden layer only, so their random row is called "random".
# It is identical to "random@hidden" in the original run, so the original is used above.


def load_curve(folder: Path, method: str) -> tuple[np.ndarray, list[int]]:
    """Return (seeds x ks array of WGA in %, seeds found)."""
    files = sorted(folder.glob("stop_seed*.json"))
    if not files:
        raise SystemExit(f"No stop_seed*.json files in {folder}")
    rows, seeds = [], []
    for f in files:
        d = json.loads(f.read_text())
        entry = next((m for m in d["methods"] if m["method"] == method), None)
        if entry is None:
            raise SystemExit(f"{f}: no method '{method}' (found {[m['method'] for m in d['methods']]})")
        by_k = {row["k"]: row["wga"] for row in entry["test_sweep"]}
        rows.append([100 * by_k[k] for k in KS])
        seeds.append(d["seed"])
    return np.array(rows), seeds


def bootstrap_band(values: np.ndarray, n: int = 10_000, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """95% bootstrap CI of the mean over seeds, per k (values: seeds x ks)."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, values.shape[0], size=(n, values.shape[0]))
    means = values[idx].mean(axis=1)                 # n x ks
    return np.percentile(means, 2.5, axis=0), np.percentile(means, 97.5, axis=0)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", default="runs/phase2_k5_corr0.995_sev4_noise0.0")
    p.add_argument("--out", default="figs")
    p.add_argument("--bands", default="Random (hidden),SAE: confident-only",
                   help="comma-separated series that get a 95%% CI band ('all', 'none', or labels)")
    args = p.parse_args()

    run_dir, out = Path(args.run_dir), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                         "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(5.5, 3.2))      # 5.5 in = NeurIPS text width

    unedited = None
    for label, sub, method, color, marker, ls in SERIES:
        vals, seeds = load_curve(run_dir / sub, method)
        if len(seeds) != 8:
            print(f"warning: {label} has {len(seeds)} seeds: {seeds}")
        mean = vals.mean(axis=0)
        unedited = mean[0]                           # k = 0 is the same unedited model for every series
        wanted = args.bands.split(",")
        if args.bands == "all" or (args.bands != "none" and label in wanted):
            lo, hi = bootstrap_band(vals)
            ax.fill_between(KS, lo, hi, color=color, alpha=0.15, linewidth=0)
        ax.plot(KS, mean, color=color, linestyle=ls, linewidth=2, marker=marker, markersize=4,
                markevery=[KS.index(k) for k in (8, 16, 32, 64)], label=label)
        print(f"{label:<22} " + "  ".join(f"k={k}: {mean[KS.index(k)]:5.1f}" for k in (8, 16, 32, 64)))

    ax.axhline(unedited, color="#222222", linestyle=":", linewidth=1.2)
    ax.text(63, unedited + 0.8, f"Unedited ERM ({unedited:.1f})", ha="right", va="bottom", fontsize=8,
            color="#222222")

    ax.set_xlabel("Hidden units pruned (k)")
    ax.set_ylabel("Worst-group accuracy (%)")
    ax.set_xticks([0, 8, 16, 32, 48, 64])
    ax.set_xlim(0, 64)
    ax.set_ylim(0, 60)
    ax.grid(axis="y", color="#DDDDDD", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=4, fontsize=8,
              handlelength=2.2, columnspacing=1.2)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        path = out / f"mistake_filter_wga_vs_k.{ext}"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        print(f"saved {path}")


if __name__ == "__main__":
    main()