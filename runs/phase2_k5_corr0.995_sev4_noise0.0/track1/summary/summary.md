# Phase 2 Track 1 summary: Multi-Shortcut MNIST (LfF-style, 5 cues)

Seeds: [0, 1, 2, 3, 4, 5, 6, 7] (8). Train correlation 0.995, test 0.1, color severity 4, pixel noise 0.0, cues ['tint', 'patch', 'border', 'stripes', 'dots'].
All ± values: mean [95% bootstrap interval over seeds], in percentage points.

## How to read this
- **Cue gap**: test accuracy on images whose cue matches the digit minus images whose cue points to another digit. 0 = the model ignores that cue. A method that removes a shortcut makes its gap *shrink*.
- **Clean acc**: accuracy on images with no cue. A drop means the method damaged real digit reading.
- **WGA**: worst of the 100 (digit, cue value) cells. Noisy with ~80 images per cell, so trust the cue gaps more.
- **Oracle k** rows use test group labels and are a reference only.
- A smaller gap only counts as "shortcut removed" if clean acc stays high. When a method wrecks the model (clean acc near 10% = chance), every gap also falls to ~0, which is damage, not debiasing.

## 1. ERM baseline (before pruning)

| metric | mean [95% CI] |
|---|---|
| overall acc | 88.8 [87.8, 89.8] |
| WGA | 37.1 [26.4, 47.7] |
| clean acc | 98.4 [98.0, 98.8] |
| gap: tint | 19.0 [15.4, 22.0] |
| gap: patch | 10.2 [8.8, 11.6] |
| gap: border | 25.2 [22.7, 27.8] |
| gap: stripes | 13.2 [11.0, 16.5] |
| gap: dots | 5.4 [4.5, 6.6] |

![ERM cue gaps](fig1_erm_cue_gaps.png)

## 2. Where the calibration mistakes come from

Mistake-driven methods (SAE-guided, gradient) only see the model's mistakes on the score half of cal. If those mistakes are not caused by a shortcut, the methods have no shortcut signal to follow.

| slice | mistakes per seed |
|---|---|
| clean | 14.6 [12.6, 16.9] |
| tint | 4.0 [2.9, 5.6] |
| patch | 1.1 [0.6, 1.6] |
| border | 1.9 [0.6, 3.1] |
| stripes | 2.8 [1.2, 4.5] |
| dots | 2.1 [1.1, 3.1] |

Share of mistakes on CLEAN images (no shortcut present): **57.2 [49.7, 64.7]%** of 26 mistakes per seed.

![Mistake mix](fig4_mistake_mix.png)

## 3. Test sweep at fixed budgets (reference)

Change vs the unedited model, same seed. Negative Δ mean gap = shortcuts weakened.

| method | k | Δ WGA | Δ clean acc | Δ mean cue gap |
|---|---|---|---|---|
| sae_guided | 8 | -2.9 [-9.8, 4.0] | -0.4 [-0.7, -0.0] | +0.9 [-0.2, 1.9] |
| sae_guided | 16 | -16.2 [-26.8, -4.1] | -1.7 [-2.3, -1.0] | +3.4 [1.9, 4.5] |
| sae_guided | 32 | -24.5 [-35.7, -13.4] | -5.9 [-8.6, -3.6] | +6.5 [3.4, 9.6] |
| sae_guided | 64 | -36.9 [-47.7, -26.2] | -40.7 [-47.2, -34.6] | +3.0 [-0.6, 6.8] |
| oneshot_gradient | 8 | -14.7 [-28.1, 1.0] | -3.3 [-5.0, -1.7] | +8.7 [4.7, 12.4] |
| oneshot_gradient | 16 | -25.2 [-41.7, -8.6] | -14.6 [-22.0, -7.6] | +13.1 [8.0, 17.5] |
| oneshot_gradient | 32 | -34.9 [-46.6, -22.7] | -28.1 [-38.0, -18.7] | +15.5 [9.5, 21.0] |
| oneshot_gradient | 64 | -37.0 [-47.7, -26.2] | -46.4 [-54.3, -38.1] | +4.8 [-2.2, 10.9] |
| iterative_gradient | 8 | -15.2 [-28.6, -2.4] | -2.2 [-3.4, -1.0] | +9.9 [6.0, 14.1] |
| iterative_gradient | 16 | -22.0 [-34.4, -10.0] | -3.3 [-5.6, -1.8] | +13.6 [9.6, 18.1] |
| iterative_gradient | 32 | -22.2 [-34.3, -9.9] | -6.2 [-9.0, -3.7] | +15.2 [11.1, 19.5] |
| iterative_gradient | 64 | -26.5 [-40.2, -11.3] | -10.6 [-14.4, -7.4] | +19.1 [16.0, 22.4] |
| magnitude | 8 | +0.0 [0.0, 0.0] | +0.0 [0.0, 0.0] | +0.0 [0.0, 0.0] |
| magnitude | 16 | +0.0 [0.0, 0.0] | +0.0 [0.0, 0.0] | +0.0 [0.0, 0.0] |
| magnitude | 32 | +0.0 [0.0, 0.0] | +0.0 [0.0, 0.0] | -0.0 [-0.0, 0.0] |
| magnitude | 64 | +0.1 [-0.7, 0.8] | +0.0 [-0.0, 0.1] | -0.3 [-0.5, -0.1] |
| random | 8 | -0.8 [-7.7, 8.7] | -0.5 [-0.7, -0.3] | +1.5 [0.4, 2.6] |
| random | 16 | -7.2 [-13.0, -1.3] | -0.6 [-0.9, -0.4] | +2.4 [0.7, 4.6] |
| random | 32 | -8.6 [-21.5, 4.2] | -1.9 [-3.4, -0.7] | +3.8 [0.3, 7.9] |
| random | 64 | -16.9 [-31.6, -2.9] | -7.6 [-14.8, -2.9] | +7.9 [3.0, 12.7] |
| oneshot_gradient@conv1 | 8 | -27.8 [-38.3, -17.4] | -8.2 [-14.7, -3.6] | +12.9 [8.2, 17.6] |
| oneshot_gradient@conv1 | 16 | -31.7 [-43.6, -20.2] | -17.8 [-27.0, -9.7] | +13.3 [7.0, 19.0] |
| oneshot_gradient@conv1 | 32 | -37.1 [-47.7, -26.4] | -89.0 [-89.9, -88.1] | -14.2 [-15.5, -12.9] |
| oneshot_gradient@conv2 | 8 | -8.8 [-15.9, -0.9] | -1.0 [-1.6, -0.5] | +4.9 [2.8, 6.9] |
| oneshot_gradient@conv2 | 16 | -18.6 [-27.6, -10.2] | -3.4 [-4.1, -2.7] | +8.0 [5.8, 10.7] |
| oneshot_gradient@conv2 | 32 | -19.6 [-31.8, -7.9] | -9.8 [-14.2, -6.4] | +10.8 [7.6, 14.2] |
| oneshot_gradient@conv2 | 64 | -37.1 [-47.7, -26.4] | -88.2 [-88.6, -87.7] | -14.8 [-16.2, -13.3] |
| oneshot_gradient@hidden | 8 | +2.1 [-12.8, 16.9] | -0.5 [-0.9, -0.1] | +1.3 [-0.5, 3.3] |
| oneshot_gradient@hidden | 16 | -5.3 [-22.5, 13.0] | -2.4 [-4.3, -1.0] | +3.6 [1.1, 6.0] |
| oneshot_gradient@hidden | 32 | -31.2 [-43.2, -17.7] | -11.0 [-16.0, -7.2] | +9.1 [5.0, 12.5] |
| oneshot_gradient@hidden | 64 | -37.1 [-47.7, -26.4] | -32.7 [-37.2, -28.0] | +9.1 [5.9, 11.9] |
| random@conv1 | 8 | -5.9 [-18.0, 5.0] | -1.0 [-2.1, -0.1] | +1.6 [-1.4, 4.9] |
| random@conv1 | 16 | -19.5 [-34.4, -4.8] | -3.8 [-5.9, -2.1] | +5.3 [2.2, 8.8] |
| random@conv1 | 32 | -37.1 [-47.7, -26.4] | -89.0 [-89.9, -88.1] | -14.2 [-15.5, -12.9] |
| random@conv2 | 8 | -4.9 [-8.2, -1.9] | -0.8 [-1.5, -0.2] | +1.4 [0.3, 2.7] |
| random@conv2 | 16 | -7.4 [-12.0, -3.7] | -1.2 [-1.9, -0.6] | +2.9 [1.1, 4.7] |
| random@conv2 | 32 | -11.9 [-18.2, -5.6] | -2.7 [-3.4, -1.9] | +6.6 [3.2, 10.1] |
| random@conv2 | 64 | -37.1 [-47.7, -26.4] | -88.2 [-88.6, -87.7] | -14.8 [-16.2, -13.3] |
| random@hidden | 8 | +1.8 [-3.7, 7.6] | -0.1 [-0.3, 0.0] | +0.3 [-0.4, 0.9] |
| random@hidden | 16 | -3.9 [-12.1, 4.2] | -0.2 [-0.4, -0.1] | +0.8 [0.2, 1.5] |
| random@hidden | 32 | -6.5 [-14.0, 0.2] | -0.5 [-0.7, -0.3] | +1.6 [0.6, 2.7] |
| random@hidden | 64 | -26.0 [-37.6, -15.2] | -4.6 [-6.0, -3.3] | +8.8 [6.9, 10.7] |

![Cue gaps vs k](fig2_cue_gaps_vs_k.png)

![WGA and clean vs k](fig3_wga_clean_vs_k.png)

## 4. Does each method beat random? (paired over seeds)

Difference (method − random) in the change of each metric at the same k, paired by seed. An interval that excludes 0 is a reliable difference.

| method | k | WGA diff | mean-gap diff (negative = removes more shortcut) |
|---|---|---|---|
| sae_guided | 8 | -2.1 [-10.1, 5.3] | -0.6 [-1.6, 0.3] |
| sae_guided | 16 | -9.0 [-18.3, 1.8] | +1.0 [-1.2, 3.0] |
| sae_guided | 32 | -15.9 [-27.2, -6.1] | +2.7 [-1.8, 7.6] |
| sae_guided | 64 | -20.0 [-29.2, -10.5] | -4.9 [-10.8, 1.1] |
| oneshot_gradient | 8 | -13.8 [-28.2, 2.6] | +7.2 [3.2, 10.8] |
| oneshot_gradient | 16 | -18.0 [-33.4, -2.5] | +10.7 [6.0, 14.7] |
| oneshot_gradient | 32 | -26.3 [-35.5, -17.7] | +11.7 [5.6, 18.0] |
| oneshot_gradient | 64 | -20.0 [-29.2, -10.5] | -3.1 [-11.7, 4.6] |
| iterative_gradient | 8 | -14.3 [-29.8, -0.4] | +8.5 [4.6, 12.7] |
| iterative_gradient | 16 | -14.8 [-26.1, -5.5] | +11.2 [6.5, 15.9] |
| iterative_gradient | 32 | -13.5 [-28.0, 0.3] | +11.4 [3.3, 18.1] |
| iterative_gradient | 64 | -9.6 [-22.7, 4.6] | +11.2 [4.5, 17.3] |
| magnitude | 8 | +0.8 [-8.7, 7.8] | -1.5 [-2.6, -0.4] |
| magnitude | 16 | +7.2 [1.2, 13.1] | -2.4 [-4.6, -0.7] |
| magnitude | 32 | +8.6 [-3.8, 21.6] | -3.8 [-8.0, -0.3] |
| magnitude | 64 | +17.1 [2.6, 32.1] | -8.2 [-13.3, -3.1] |

## 5. Label-free stopping rules

Where each rule stopped (k), and the result on test, as change vs the unedited model.

| method | rule | k chosen (mean, range) | Δ WGA | Δ clean acc | Δ mean cue gap |
|---|---|---|---|---|---|
| sae_guided | fixed | 64.0 (64–64) | -36.9 [-47.7, -26.2] | -40.7 [-47.2, -34.6] | +3.0 [-0.6, 6.8] |
| sae_guided | loss_plateau | 2.5 (0–12) | +2.1 [0.2, 4.6] | +0.0 [-0.1, 0.1] | -0.2 [-1.0, 0.6] |
| sae_guided | acc_drop | 16.5 (8–32) | -10.9 [-18.1, -1.6] | -1.5 [-2.6, -0.7] | +2.3 [0.7, 3.7] |
| sae_guided | balanced_acc_plateau | 17.0 (4–28) | -13.6 [-19.0, -8.3] | -1.8 [-3.2, -0.6] | +2.2 [0.5, 4.3] |
| oneshot_gradient | fixed | 64.0 (64–64) | -37.0 [-47.7, -26.2] | -46.4 [-54.3, -38.1] | +4.8 [-2.2, 10.9] |
| oneshot_gradient | loss_plateau | 0.5 (0–4) | +2.1 [0.0, 6.2] | -0.1 [-0.2, 0.0] | -0.0 [-0.1, 0.0] |
| oneshot_gradient | acc_drop | 7.0 (0–20) | -3.0 [-9.7, 3.0] | -1.2 [-1.7, -0.6] | +4.3 [1.6, 7.0] |
| oneshot_gradient | balanced_acc_plateau | 11.5 (4–28) | -14.2 [-31.0, 3.9] | -4.9 [-7.3, -2.7] | +8.5 [4.3, 13.2] |
| iterative_gradient | fixed | 64.0 (64–64) | -26.5 [-40.2, -11.3] | -10.6 [-14.4, -7.4] | +19.1 [16.0, 22.4] |
| iterative_gradient | loss_plateau | 0.5 (0–4) | +2.1 [0.0, 6.2] | -0.1 [-0.2, 0.0] | -0.0 [-0.1, 0.0] |
| iterative_gradient | acc_drop | 7.5 (0–20) | -6.7 [-13.2, -0.2] | -0.9 [-1.4, -0.4] | +5.8 [2.6, 9.1] |
| iterative_gradient | balanced_acc_plateau | 9.5 (4–16) | -21.8 [-31.4, -13.1] | -2.1 [-3.1, -1.2] | +11.6 [7.7, 15.9] |
| magnitude | fixed | 64.0 (64–64) | +0.1 [-0.7, 0.8] | +0.0 [-0.0, 0.1] | -0.3 [-0.5, -0.1] |
| magnitude | loss_plateau | 0.0 (0–0) | +0.0 [0.0, 0.0] | +0.0 [0.0, 0.0] | +0.0 [0.0, 0.0] |
| magnitude | acc_drop | 64.0 (64–64) | +0.1 [-0.7, 0.8] | +0.0 [-0.0, 0.1] | -0.3 [-0.5, -0.1] |
| magnitude | balanced_acc_plateau | 0.0 (0–0) | +0.0 [0.0, 0.0] | +0.0 [0.0, 0.0] | +0.0 [0.0, 0.0] |
| random | fixed | 64.0 (64–64) | -16.9 [-31.6, -2.9] | -7.6 [-14.8, -2.9] | +7.9 [3.0, 12.7] |
| random | loss_plateau | 0.0 (0–0) | +0.0 [0.0, 0.0] | +0.0 [0.0, 0.0] | +0.0 [0.0, 0.0] |
| random | acc_drop | 42.5 (16–64) | -10.2 [-19.7, 1.3] | -1.7 [-2.0, -1.3] | +4.1 [1.3, 6.6] |
| random | balanced_acc_plateau | 18.5 (8–48) | -4.5 [-10.5, 1.4] | -1.1 [-1.6, -0.6] | +2.7 [1.7, 3.6] |
| oneshot_gradient@conv1 | fixed | 32.0 (32–32) | -37.1 [-47.7, -26.4] | -89.0 [-89.9, -88.1] | -14.2 [-15.5, -12.9] |
| oneshot_gradient@conv1 | loss_plateau | 0.0 (0–0) | +0.0 [0.0, 0.0] | +0.0 [0.0, 0.0] | +0.0 [0.0, 0.0] |
| oneshot_gradient@conv1 | acc_drop | 4.0 (0–12) | -3.3 [-12.0, 5.1] | -0.8 [-1.2, -0.4] | +3.5 [1.3, 6.2] |
| oneshot_gradient@conv1 | balanced_acc_plateau | 5.0 (4–12) | -11.4 [-17.2, -4.3] | -3.4 [-7.0, -0.9] | +9.3 [5.5, 13.7] |
| oneshot_gradient@conv2 | fixed | 64.0 (64–64) | -37.1 [-47.7, -26.4] | -88.2 [-88.6, -87.7] | -14.8 [-16.2, -13.3] |
| oneshot_gradient@conv2 | loss_plateau | 0.5 (0–4) | +2.0 [0.0, 6.0] | -0.0 [-0.0, 0.0] | -0.0 [-0.1, 0.0] |
| oneshot_gradient@conv2 | acc_drop | 11.5 (4–24) | -12.0 [-21.2, -3.3] | -1.6 [-2.2, -1.1] | +6.1 [4.0, 8.5] |
| oneshot_gradient@conv2 | balanced_acc_plateau | 14.0 (4–32) | -13.2 [-20.1, -5.8] | -3.3 [-5.5, -1.4] | +5.7 [3.6, 7.7] |
| oneshot_gradient@hidden | fixed | 64.0 (64–64) | -37.1 [-47.7, -26.4] | -32.7 [-37.2, -28.0] | +9.1 [5.9, 11.9] |
| oneshot_gradient@hidden | loss_plateau | 2.0 (0–4) | +5.2 [-1.7, 14.4] | +0.1 [-0.0, 0.3] | -0.6 [-1.3, -0.1] |
| oneshot_gradient@hidden | acc_drop | 16.0 (8–24) | -7.8 [-20.2, 6.5] | -1.9 [-2.7, -1.1] | +3.9 [2.3, 5.4] |
| oneshot_gradient@hidden | balanced_acc_plateau | 15.0 (4–32) | -6.9 [-20.5, 6.9] | -1.6 [-2.9, -0.5] | +3.4 [0.9, 6.2] |
| random@conv1 | fixed | 32.0 (32–32) | -37.1 [-47.7, -26.4] | -89.0 [-89.9, -88.1] | -14.2 [-15.5, -12.9] |
| random@conv1 | loss_plateau | 0.5 (0–4) | +1.0 [0.0, 2.9] | +0.0 [0.0, 0.1] | -0.1 [-0.3, 0.0] |
| random@conv1 | acc_drop | 12.5 (4–20) | -14.2 [-24.4, -5.1] | -1.6 [-2.0, -1.2] | +4.0 [1.2, 7.4] |
| random@conv1 | balanced_acc_plateau | 9.0 (0–20) | -8.1 [-21.0, 2.9] | -1.9 [-4.0, -0.5] | +4.7 [0.6, 9.9] |
| random@conv2 | fixed | 64.0 (64–64) | -37.1 [-47.7, -26.4] | -88.2 [-88.6, -87.7] | -14.8 [-16.2, -13.3] |
| random@conv2 | loss_plateau | 0.0 (0–0) | +0.0 [0.0, 0.0] | +0.0 [0.0, 0.0] | +0.0 [0.0, 0.0] |
| random@conv2 | acc_drop | 30.5 (24–36) | -12.3 [-18.4, -6.2] | -2.5 [-3.1, -1.9] | +5.9 [3.4, 8.1] |
| random@conv2 | balanced_acc_plateau | 13.0 (4–24) | -7.4 [-10.9, -3.9] | -1.1 [-1.6, -0.6] | +2.8 [1.3, 4.4] |
| random@hidden | fixed | 64.0 (64–64) | -26.0 [-37.6, -15.2] | -4.6 [-6.0, -3.3] | +8.8 [6.9, 10.7] |
| random@hidden | loss_plateau | 1.5 (0–8) | +3.4 [0.0, 7.9] | +0.0 [0.0, 0.1] | -0.2 [-0.7, 0.1] |
| random@hidden | acc_drop | 50.0 (40–64) | -14.8 [-23.1, -6.5] | -1.8 [-2.3, -1.3] | +4.5 [2.5, 6.8] |
| random@hidden | balanced_acc_plateau | 12.0 (0–32) | -0.6 [-5.9, 5.4] | -0.2 [-0.3, -0.1] | +0.5 [0.1, 1.0] |
