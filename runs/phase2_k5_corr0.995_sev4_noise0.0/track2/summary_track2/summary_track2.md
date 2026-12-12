# Phase 2 Track 2 summary: direction projection and baselines (8 seeds)

Seeds [0, 1, 2, 3, 4, 5, 6, 7]; train correlation 0.995; recalibrate=True; center=False; max rank 8; SAE rule attribution.
Tables: mean ± standard deviation across seeds (Phase 1 format). Bracketed values: paired 95% bootstrap CI of a difference; an interval that excludes 0 is a reliable difference.
Cue gap = aligned − conflicting test accuracy for that cue type (0 = cue ignored; lower after an edit = shortcut weakened, if clean accuracy holds).

## 1. Main comparison (projection rank chosen by `loss_plateau`; baselines as configured)

| Method | Overall acc (%) | WGA (%) | Clean acc (%) | Mean cue gap (pts) | Rank chosen |
|---|---|---|---|---|---|
| Unedited ERM | 88.8 ± 1.6 | 37.1 ± 16.9 | 98.4 ± 0.7 | 14.6 ± 2.0 | 0 |
| SAE projection | 88.7 ± 1.5 | 39.7 ± 15.3 | 98.5 ± 0.7 | 14.7 ± 2.0 | 0.12 |
| Mistake-PCA | 88.8 ± 1.6 | 37.1 ± 16.9 | 98.4 ± 0.7 | 14.6 ± 2.0 | 0.00 |
| Mean-difference | 88.8 ± 1.5 | 41.9 ± 15.0 | 98.6 ± 0.5 | 14.6 ± 2.0 | 0.38 |
| Random projection | 89.4 ± 1.3 | 48.1 ± 13.0 | 98.6 ± 0.6 | 13.7 ± 1.6 | 0.62 |
| AFR (group labels for selection) | 88.7 ± 1.6 | 37.3 ± 17.0 | 98.4 ± 0.7 | 14.6 ± 2.0 | 0.00 |
| Label-free AFR | 87.0 ± 2.2 | 32.7 ± 19.6 | 97.3 ± 1.6 | 16.4 ± 2.4 | 0.00 |
| NeuronTune | 15.8 ± 3.6 | 0.0 ± 0.0 | 16.7 ± 4.3 | 1.4 ± 1.3 | 77.88 |
| DFR (group-supervised reference) | 73.1 ± 4.4 | 6.3 ± 6.9 | 83.2 ± 5.4 | 18.0 ± 2.8 | 0.00 |
| LEACE, all cues (concept oracle) | 81.3 ± 2.8 | 38.7 ± 10.4 | 91.6 ± 2.1 | 16.5 ± 2.8 | 1.00 |

## 2. Label-free stopping rules (mean WGA %, mean rank chosen in brackets)

| Method | fixed | loss_plateau | acc_drop | balanced_acc_plateau |
|---|---|---|---|---|
| SAE projection | 30.4 (r 8.0) | 39.7 (r 0.1) | 32.1 (r 7.4) | 38.3 (r 2.5) |
| Mistake-PCA | 9.1 (r 8.0) | 37.1 (r 0.0) | 29.3 (r 1.9) | 31.9 (r 1.8) |
| Mean-difference | 40.6 (r 1.0) | 41.9 (r 0.4) | 40.6 (r 1.0) | 40.6 (r 1.0) |
| Random projection | 48.9 (r 8.0) | 48.1 (r 0.6) | 48.9 (r 8.0) | 50.6 (r 2.0) |

## 3. Fixed-rank projection sweep (every seed projects out exactly k directions)

**WGA (%), mean ± SD**

| Method | Rank 1 | Rank 2 | Rank 4 | Rank 8 |
|---|---|---|---|---|
| SAE projection | 38.5 ± 4.4 | 37.3 ± 6.3 | 34.1 ± 5.9 | 30.4 ± 8.7 |
| Mistake-PCA | 33.2 ± 12.7 | 28.0 ± 10.7 | 16.9 ± 9.7 | 9.1 ± 6.9 |
| Mean-difference | 40.6 ± 9.5 | — | — | — |
| Random projection | 50.8 ± 8.3 | 50.3 ± 9.6 | 49.6 ± 7.9 | 48.9 ± 7.6 |

**Mean cue gap (pts), mean ± SD**

| Method | Rank 1 | Rank 2 | Rank 4 | Rank 8 |
|---|---|---|---|---|
| SAE projection | 15.9 ± 1.7 | 16.8 ± 1.8 | 19.5 ± 2.4 | 21.9 ± 3.8 |
| Mistake-PCA | 18.9 ± 2.4 | 24.3 ± 3.1 | 32.5 ± 5.2 | 37.1 ± 3.7 |
| Mean-difference | 15.5 ± 1.9 | — | — | — |
| Random projection | 13.7 ± 1.9 | 13.8 ± 1.9 | 13.8 ± 1.9 | 13.8 ± 1.9 |

**Clean acc (%), mean ± SD**

| Method | Rank 1 | Rank 2 | Rank 4 | Rank 8 |
|---|---|---|---|---|
| SAE projection | 98.4 ± 0.5 | 98.2 ± 0.4 | 97.5 ± 0.8 | 96.2 ± 2.0 |
| Mistake-PCA | 97.5 ± 0.7 | 96.1 ± 1.1 | 91.8 ± 2.9 | 80.4 ± 5.7 |
| Mean-difference | 98.5 ± 0.6 | — | — | — |
| Random projection | 98.6 ± 0.5 | 98.6 ± 0.5 | 98.6 ± 0.5 | 98.6 ± 0.5 |

![WGA vs rank](figT1_wga_vs_rank.png)

![Cue gap vs rank](figT2_cue_gap_vs_rank.png)

## 4. LEACE (concept oracle): which shortcuts are linearly erasable?

Cue gap per cue type (pts, mean ± SD). Diagonal of the `leace@<cue>` rows = the cue that row erases.

| Edit | tint | patch | border | stripes | dots | WGA (%) | Clean acc (%) |
|---|---|---|---|---|---|---|---|
| Unedited ERM | 19.0 ± 5.1 | 10.2 ± 2.2 | 25.2 ± 4.0 | 13.2 ± 4.6 | 5.4 ± 1.6 | 37.1 ± 16.9 | 98.4 ± 0.7 |
| LEACE, all cues | 30.5 ± 3.6 | 6.2 ± 5.7 | 22.2 ± 4.9 | 16.1 ± 3.0 | 7.3 ± 3.3 | 38.7 ± 10.4 | 91.6 ± 2.1 |
| leace@tint | **31.2 ± 3.3** | 11.0 ± 1.6 | 20.5 ± 3.7 | 14.0 ± 2.1 | 6.3 ± 0.8 | 45.1 ± 4.8 | 96.5 ± 0.5 |
| leace@patch | 20.9 ± 4.8 | **4.5 ± 0.8** | 28.1 ± 3.5 | 13.7 ± 4.0 | 4.3 ± 1.2 | 52.0 ± 7.5 | 98.2 ± 0.5 |
| leace@border | 18.6 ± 5.4 | 8.5 ± 1.6 | **5.6 ± 2.4** | 11.0 ± 3.4 | 4.1 ± 1.0 | 55.1 ± 10.8 | 98.4 ± 0.6 |
| leace@stripes | 19.7 ± 4.4 | 10.6 ± 1.7 | 23.6 ± 2.4 | **11.2 ± 2.3** | 4.6 ± 0.8 | 44.6 ± 11.8 | 98.2 ± 0.7 |
| leace@dots | 17.2 ± 4.2 | 9.3 ± 1.8 | 20.8 ± 3.1 | 10.2 ± 1.7 | **5.0 ± 1.1** | 50.6 ± 8.5 | 98.2 ± 0.4 |

![LEACE per cue](figT3_leace_per_cue.png)

## 5. Paired comparisons (difference, 95% paired bootstrap CI over seeds)

| Comparison | WGA diff (pts) | Mean cue gap diff (pts) | Clean acc diff (pts) |
|---|---|---|---|
| SAE − Random projection (loss_plateau) | -8.4 [-19.9, 1.0] | +1.0 [0.4, 1.6] | -0.2 [-0.4, 0.1] |
| SAE − Random projection (fixed rank 1) | -12.3 [-18.3, -5.9] | +2.2 [1.7, 2.8] | -0.2 [-0.4, -0.1] |
| SAE − Random projection (fixed rank 2) | -13.0 [-19.3, -6.2] | +3.0 [1.9, 4.2] | -0.4 [-0.5, -0.2] |
| SAE − Random projection (fixed rank 4) | -15.4 [-21.4, -9.6] | +5.8 [3.9, 7.8] | -1.1 [-1.5, -0.7] |
| SAE − Random projection (fixed rank 8) | -18.5 [-24.2, -13.3] | +8.0 [5.7, 10.3] | -2.4 [-3.7, -1.4] |
| LEACE, all cues (concept oracle) − ERM | +1.6 [-6.1, 8.5] | +1.9 [-0.3, 4.2] | -6.8 [-7.9, -5.5] |
| Label-free AFR − ERM | -4.4 [-23.7, 14.0] | +1.8 [-0.3, 4.2] | -1.1 [-2.1, -0.2] |
| DFR (group-supervised reference) − ERM | -30.9 [-42.1, -20.0] | +3.4 [1.1, 5.8] | -15.2 [-18.5, -11.6] |

Per-cue LEACE: change in the erased cue's own gap vs ERM (negative = that shortcut weakened):

| Edit | Own-cue gap change (pts) |
|---|---|
| leace@tint | +12.2 [10.1, 14.6] |
| leace@patch | -5.6 [-6.8, -4.7] |
| leace@border | -19.6 [-22.3, -17.0] |
| leace@stripes | -2.0 [-4.8, 0.1] |
| leace@dots | -0.5 [-1.2, 0.2] |
