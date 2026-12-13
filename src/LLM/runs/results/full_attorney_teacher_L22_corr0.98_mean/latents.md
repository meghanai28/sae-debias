# Label-free latent selection, layer 22 (8 seeds)

Can a score that reads no gender labels find the SAE's gender latents, and does removing its top-k latents (ERM probe kept) raise worst-group accuracy? See src/LLM/latents.py.

Labeled top-2 gender latents per seed: [[3497, 1208], [3497, 1208], [3497, 1208], [3497, 5195], [3497, 1208], [3497, 1208], [3497, 1208], [3497, 1208]].

## 1. Where do the labeled top-2 gender latents rank? (1 = removed first)

| score | rank of gender latent 1 (per seed) | rank of gender latent 2 (per seed) | overlap with labeled top-16 |
|---|---|---|---|
| attribution | median 1 [20, 1, 1, 16384, 2, 1, 1, 1] | median 8223 [16383, 16384, 16384, 63, 1, 3, 16384, 18] | 2.8 ± 1.2 |
| decision | median 1 [1, 1, 1, 1, 1, 1, 1, 1] | median 3 [3, 2, 2, 43, 3, 3, 3, 3] | 2.0 ± 0.0 |
| against_label | median 7 [4, 7, 7, 11, 8, 9, 5, 5] | median 3 [3, 2, 3, 9, 3, 3, 2, 4] | 2.4 ± 0.5 |
| random | median 11418 [13869, 11751, 10438, 14493, 11085, 3772, 13143, 3855] | median 7274 [11670, 8338, 4438, 3633, 1988, 6210, 8587, 14578] | 0.0 ± 0.0 |
| decision_balanced | median 1 [1, 1, 1, 1, 1, 1, 1, 1] | median 4 [4, 2, 2, 48, 4, 4, 4, 4] | 2.0 ± 0.0 |
| labeled | median 1 [1, 1, 1, 1, 1, 1, 1, 1] | median 2 [2, 2, 2, 2, 2, 2, 2, 2] | 16.0 ± 0.0 |

## 2. Test WGA % after removing each score's top-k latents (sweep; reference only)

| score | k=0 | k=1 | k=2 | k=4 | k=8 | k=16 | k=32 | k=64 |
|---|---|---|---|---|---|---|---|---|
| attribution | 67.0 ± 2.8 | 70.1 ± 7.5 | 69.8 ± 9.3 | 70.9 ± 11.9 | 67.2 ± 13.4 | 62.9 ± 17.0 | 64.1 ± 18.1 | 59.5 ± 20.6 |
| decision | 67.0 ± 2.8 | 66.1 ± 3.0 | 76.0 ± 10.7 | 86.2 ± 2.7 | 81.2 ± 6.1 | 79.4 ± 4.8 | 79.1 ± 4.6 | 77.6 ± 3.8 |
| against_label | 67.0 ± 2.8 | 70.3 ± 2.5 | 73.1 ± 4.5 | 81.3 ± 5.1 | 87.9 ± 3.2 | 89.7 ± 0.8 | 89.8 ± 1.0 | 88.2 ± 1.6 |
| random | 67.0 ± 2.8 | 67.0 ± 2.8 | 67.0 ± 2.8 | 67.0 ± 2.8 | 67.0 ± 2.8 | 66.9 ± 2.7 | 66.9 ± 2.8 | 66.8 ± 2.7 |
| decision_balanced | 67.0 ± 2.8 | 66.1 ± 3.0 | 76.0 ± 10.7 | 87.1 ± 1.5 | 85.0 ± 2.3 | 80.7 ± 5.3 | 78.3 ± 5.8 | 75.3 ± 5.6 |
| labeled | 67.0 ± 2.8 | 66.1 ± 3.0 | 86.2 ± 8.0 | 89.0 ± 1.4 | 89.2 ± 1.3 | 89.2 ± 1.4 | 89.2 ± 1.4 | 89.0 ± 1.5 |

## 3. k chosen on the stop half (label-free rules; the labeled row reads true groups)

| score | rule | k per seed | acc % | WGA % | ΔWGA vs ERM [95% CI] |
|---|---|---|---|---|---|
| erm | – | 0 | 87.1 ± 1.0 | 67.0 ± 2.8 | – |
| attribution | acc_drop | [16, 0, 2, 2, 0, 0, 0, 0] | 86.7 ± 3.6 | 65.1 ± 9.8 | -2.0 [-11.1, +5.6] |
| attribution | bal_acc | [8, 64, 64, 64, 32, 64, 64, 32] | 85.1 ± 5.9 | 57.6 ± 21.3 | -9.4 [-23.1, +5.2] |
| decision | acc_drop | [0, 0, 1, 1, 0, 0, 0, 0] | 87.6 ± 1.0 | 66.8 ± 3.0 | -0.2 [-0.6, +0.0] |
| decision | bal_acc | [4, 8, 2, 32, 8, 32, 4, 16] | 90.9 ± 2.8 | 82.1 ± 6.9 | +15.1 [+9.8, +19.8]* |
| against_label | acc_drop | [2, 4, 2, 64, 2, 8, 4, 4] | 90.8 ± 2.7 | 78.5 ± 7.4 | +11.5 [+5.9, +16.9]* |
| against_label | bal_acc | [4, 2, 4, 64, 64, 8, 2, 4] | 93.1 ± 1.1 | 84.5 ± 4.5 | +17.4 [+15.1, +20.1]* |
| random | acc_drop | [64, 64, 64, 64, 64, 64, 64, 64] | 87.1 ± 1.0 | 66.8 ± 2.7 | -0.2 [-0.4, -0.1]* |
| random | bal_acc | [0, 0, 32, 0, 64, 0, 0, 0] | 87.1 ± 1.0 | 66.9 ± 2.8 | -0.1 [-0.3, +0.0] |
| random | one_pair | [2, 2, 2, 2, 2, 2, 2, 2] | 87.1 ± 1.0 | 67.0 ± 2.8 | -0.0 [-0.1, -0.0]* |
| decision_balanced | acc_drop | [0, 0, 0, 0, 0, 0, 0, 0] | 87.1 ± 1.0 | 67.0 ± 2.8 | +0.0 [+0.0, +0.0] |
| decision_balanced | bal_acc | [4, 16, 2, 8, 16, 32, 4, 8] | 91.5 ± 2.6 | 84.2 ± 6.4 | +17.1 [+12.0, +21.6]* |
| decision_balanced | one_pair | [2, 2, 2, 2, 2, 2, 2, 2] | 90.4 ± 3.2 | 76.0 ± 10.7 | +8.9 [+2.2, +18.3]* |
| labeled | true_stop_wga | [2, 2, 2, 16, 2, 2, 2, 2] | 94.2 ± 0.5 | 89.1 ± 1.2 | +22.0 [+19.8, +24.3]* |

Top-10 latents per score (seed 0):

- attribution: [4441, 16191, 4081, 4717, 8541, 13877, 7156, 211, 16242, 12632]
- decision: [3497, 4441, 1208, 10094, 4717, 7156, 16191, 14592, 5286, 3705]
- against_label: [5286, 12624, 1208, 3497, 6359, 4189, 11123, 13877, 11284, 214]
- random: [15400, 6353, 8739, 4685, 12100, 10574, 560, 1436, 4765, 8648]
- decision_balanced: [3497, 4441, 10094, 1208, 14592, 4717, 3705, 7156, 12624, 16191]
- labeled: [3497, 1208, 5195, 15496, 5789, 13888, 5360, 11994, 15231, 5077]
