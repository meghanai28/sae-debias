"""Summarize one results folder (seed*.json) into summary.md and rows.csv."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

from sae_debias.core.protocol import paired_bootstrap_ci
from LLM.data import GROUP_NAMES

HOW_TO_READ = """\
**How to read.** Task: {c0} vs {c1} from Bias in Bios bios, with gender as the shortcut
(training and calibration are `train_corr` aligned: male {c0}s, female {c1}s). Test is
balanced over the 4 (profession, gender) groups and the same for every seed. **WGA** = accuracy of
the worst of the 4 groups. Values are mean ± SD over seeds; ΔWGA is vs the unedited ERM probe,
with a paired bootstrap 95% CI over seeds (`*` = CI excludes 0). `label_free` rows read class
labels only. Grouping precision/recall compare the inferred conflicting set with the true one on
the stop half (diagnostic only)."""


def load_seeds(out_dir: Path) -> List[dict]:
    return [json.loads(p.read_text()) for p in sorted(Path(out_dir).glob("seed*.json"),
                                                       key=lambda p: int(p.stem[4:]))]


def _ms(xs: Sequence[float], pct: bool = True) -> str:
    xs = [x for x in xs if x is not None and not np.isnan(x)]
    if not xs:
        return "n/a"
    f = 100.0 if pct else 1.0
    return f"{f * np.mean(xs):.1f} ± {f * np.std(xs):.1f}" if len(xs) > 1 else f"{f * xs[0]:.1f}"


def _table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def _delta(by_seed: Dict[int, dict], erm: Dict[int, dict], key: str = "wga") -> str:
    common = sorted(set(by_seed) & set(erm))
    if len(common) < 2:
        return "n/a"
    d, lo, hi = paired_bootstrap_ci(np.array([by_seed[s][key] for s in common]),
                                    np.array([erm[s][key] for s in common]))
    star = "*" if lo > 0 or hi < 0 else ""
    return f"{100 * d:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]{star}"


def write_summary(out_dir) -> Path:
    out_dir = Path(out_dir)
    seeds = load_seeds(out_dir)
    if not seeds:
        raise FileNotFoundError(f"no seed*.json in {out_dir}")
    cfg = seeds[0]["config"]
    names = tuple(cfg.get("group_names", GROUP_NAMES))
    c0, c1 = cfg.get("class_names", ("professor", "nurse"))
    rows_by_method: Dict[str, Dict[int, dict]] = {}
    for sd in seeds:
        for r in sd["rows"]:
            rows_by_method.setdefault(r["method"], {})[sd["seed"]] = r
    erm = rows_by_method["erm"]
    seed_ids = [sd["seed"] for sd in seeds]

    lines = [f"# LLM pilot: {out_dir.name}", "",
             f"Seeds: {seed_ids}. Layer {cfg['layer']}, train_corr {cfg['train_corr']}, "
             f"n_train {cfg['n_train']}/class, n_cal {cfg['n_cal']}/class, grouping codes: {cfg['group_codes']}-pooled. "
             f"SAE: {cfg['sae'].get('repo')} layer {cfg['sae'].get('layer')}, width {cfg['sae'].get('width')}, "
             f"average L0 {cfg['sae'].get('average_l0')}; on our bios FVE {cfg['health'].get('fve', float('nan')):.3f}, "
             f"mean L0 {cfg['health'].get('mean_l0', float('nan')):.1f}. Pool fingerprint {cfg['pool_fingerprint']}.",
             "", HOW_TO_READ.format(c0=c0, c1=c1), ""]

    # 1. Is there a shortcut?
    lines += ["## 1. Unedited ERM probe (is there a shortcut?)", ""]
    lines.append(_table(["acc", "WGA", "aligned acc", "conflicting acc", "gap (pts)"] + list(names),
                        [[_ms([r["acc"] for r in erm.values()]), _ms([r["wga"] for r in erm.values()]),
                          _ms([r["aligned_acc"] for r in erm.values()]),
                          _ms([r["conflicting_acc"] for r in erm.values()]),
                          _ms([r["gap"] for r in erm.values()])]
                         + [_ms([r["group_acc"].get(g) for r in erm.values()]) for g in names]]))
    mistakes = [sd["erm_score_mistakes"] for sd in seeds]
    mis_conf = [sd["erm_score_mistakes_conflicting"] for sd in seeds]
    lines += ["", f"ERM mistakes on the score half per seed: {mistakes} (of which conflicting: {mis_conf}).", ""]

    # 2. Grouping quality
    lines += ["## 2. Grouping quality (stop half; true aligned/conflicting split as the answer key)", ""]
    rules = list(seeds[0]["grouping_quality"])
    grows = []
    for rule in rules:
        q = [sd["grouping_quality"][rule]["stop"] for sd in seeds]
        grows.append([rule, _ms([x["precision"] for x in q]), _ms([x["recall"] for x in q]),
                      _ms([x.get("auroc") for x in q], pct=False) if q[0].get("auroc") is not None else "n/a",
                      _ms([x["n_flagged"] for x in q], pct=False), _ms([x["n_true"] for x in q], pct=False)])
    lines += [_table(["rule", "precision %", "recall %", "AUROC", "flagged", "truly conflicting"], grows), ""]

    # 3-6. Result tables by family
    def section(title: str, families: Sequence[str]) -> None:
        trows = []
        for m, by_seed in rows_by_method.items():
            r0 = next(iter(by_seed.values()))
            if r0["family"] not in families:
                continue
            vals = list(by_seed.values())
            skipped = sum(1 for r in vals if r.get("extra", {}).get("skipped"))
            trows.append([m + (f" (skipped {skipped}/{len(vals)})" if skipped else ""), r0["supervision"],
                          _ms([r["acc"] for r in vals]), _ms([r["wga"] for r in vals]),
                          _ms([r["conflicting_acc"] for r in vals]),
                          "–" if m == "erm" else _delta(by_seed, erm)])
        lines.extend([f"## {title}", "", _table(["method", "supervision", "acc %", "WGA %",
                                                 "conflicting acc %", "ΔWGA vs ERM [95% CI]"], trows), ""])

    section("3. DFR on inferred groups (label-free)", ("erm", "dfr_inferred"))
    section("4. LEACE on inferred gender (label-free)", ("erm", "leace_inferred"))
    section("5. References (read true groups or gender)", ("erm", "reference"))
    section("6. Diagnostics (true groups used only to choose C, or the 2x2 cell)", ("erm", "diagnostic"))

    # 7. Labeled SAE oracle sweep
    sweeps = [r["extra"]["sweep"] for r in rows_by_method.get("sae_gender_oracle", {}).values()]
    if sweeps:
        ks = [e["k"] for e in sweeps[0]]
        lines += ["## 7. Labeled SAE oracle: ablate the k most gender-separating latents (ERM probe kept)", "",
                  _table(["k", "test acc %", "test WGA %"],
                         [[k, _ms([sw[i]["test_acc"] for sw in sweeps]), _ms([sw[i]["test_wga"] for sw in sweeps])]
                          for i, k in enumerate(ks)]), ""]
        top = rows_by_method["sae_gender_oracle"][seed_ids[0]]["extra"]["top_latents"]
        lines += [f"Top gender latents (seed {seed_ids[0]}; look them up on Neuronpedia, gemma-2-2b, "
                  f"layer {cfg['layer']} residual, 16k): " + ", ".join(str(t["latent"]) for t in top), ""]

    (out_dir / "summary.md").write_text("\n".join(lines))

    with open(out_dir / "rows.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["seed", "method", "family", "supervision", "acc", "wga", "aligned_acc", "conflicting_acc",
                    "skipped"] + list(names))
        for sd in seeds:
            for r in sd["rows"]:
                w.writerow([sd["seed"], r["method"], r["family"], r["supervision"], r["acc"], r["wga"],
                            r["aligned_acc"], r["conflicting_acc"], bool(r.get("extra", {}).get("skipped"))]
                           + [r["group_acc"].get(g) for g in names])
    return out_dir / "summary.md"
