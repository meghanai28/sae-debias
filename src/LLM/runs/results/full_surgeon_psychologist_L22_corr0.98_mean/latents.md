# Label-free latent selection, layer 22 (8 seeds)

Can a score that reads no gender labels find the SAE's gender latents, and does removing its top-k latents (ERM probe kept) raise worst-group accuracy? See src/LLM/latents.py.

Labeled top-2 gender latents per seed: [[3497, 1208], [3497, 5195], [3497, 1208], [3497, 1208], [3497, 1208], [3497, 1208], [3497, 1208], [3497, 1208]].

## 1. Where do the labeled top-2 gender latents rank? (1 = removed first)

| score | rank of gender latent 1 (per seed) | rank of gender latent 2 (per seed) | overlap with labeled top-16 |
|---|---|---|---|
| attribution | median 2 [2, 16384, 32, 2, 1, 2, 16383, 2] | median 1 [1, 1594, 1, 1, 2, 16384, 1, 1] | 2.1 ± 1.2 |
| decision | median 1 [1, 2, 1, 1, 1, 1, 1, 1] | median 3 [2, 260, 3, 3, 3, 3, 3, 3] | 2.4 ± 0.5 |
| against_label | median 3 [2, 4, 3, 5, 6, 3, 5, 3] | median 8 [8, 103, 9, 7, 8, 8, 9, 7] | 2.0 ± 0.0 |
| random | median 11457 [13860, 11776, 10458, 14518, 11139, 3790, 13186, 3856] | median 7425 [11654, 4058, 4447, 16002, 1998, 6227, 8623, 14622] | 0.0 ± 0.0 |
| decision_balanced | median 1 [1, 1, 1, 1, 1, 1, 1, 1] | median 2 [2, 234, 2, 2, 2, 2, 4, 2] | 2.4 ± 0.5 |
| labeled | median 1 [1, 1, 1, 1, 1, 1, 1, 1] | median 2 [2, 2, 2, 2, 2, 2, 2, 2] | 16.0 ± 0.0 |

## 2. Test WGA % after removing each score's top-k latents (sweep; reference only)

| score | k=0 | k=1 | k=2 | k=4 | k=8 | k=16 | k=32 | k=64 |
|---|---|---|---|---|---|---|---|---|
| attribution | 83.4 ± 1.4 | 83.9 ± 2.4 | 86.9 ± 6.2 | 83.1 ± 13.2 | 79.2 ± 13.3 | 75.9 ± 13.1 | 73.5 ± 13.9 | 66.2 ± 17.2 |
| decision | 83.4 ± 1.4 | 82.3 ± 2.0 | 79.4 ± 7.8 | 92.0 ± 0.6 | 80.7 ± 6.6 | 82.9 ± 4.7 | 80.9 ± 4.5 | 74.2 ± 5.6 |
| against_label | 83.4 ± 1.4 | 79.5 ± 2.1 | 76.9 ± 6.7 | 79.6 ± 6.1 | 87.8 ± 3.3 | 89.4 ± 2.7 | 88.0 ± 2.8 | 85.2 ± 3.3 |
| random | 83.4 ± 1.4 | 83.4 ± 1.4 | 83.4 ± 1.4 | 83.4 ± 1.4 | 83.4 ± 1.4 | 83.4 ± 1.4 | 83.3 ± 1.4 | 83.3 ± 1.4 |
| decision_balanced | 83.4 ± 1.4 | 82.7 ± 1.5 | 91.3 ± 2.8 | 92.0 ± 0.6 | 88.4 ± 3.6 | 82.6 ± 5.2 | 79.8 ± 6.5 | 77.0 ± 7.0 |
| labeled | 83.4 ± 1.4 | 82.7 ± 1.5 | 91.8 ± 3.7 | 93.1 ± 0.9 | 93.3 ± 1.0 | 93.0 ± 1.1 | 93.0 ± 1.1 | 93.2 ± 1.1 |

## 3. k chosen on the stop half (label-free rules; the labeled row reads true groups)

| score | rule | k per seed | acc % | WGA % | ΔWGA vs ERM [95% CI] |
|---|---|---|---|---|---|
| erm | – | 0 | 92.0 ± 0.5 | 83.4 ± 1.4 | – |
| attribution | acc_drop | [16, 2, 4, 4, 8, 32, 0, 4] | 93.9 ± 1.4 | 86.0 ± 4.9 | +2.6 [-1.4, +6.4] |
| attribution | bal_acc | [8, 64, 1, 8, 8, 4, 64, 64] | 90.2 ± 7.1 | 74.5 ± 20.8 | -9.0 [-25.7, +4.0] |
| decision | acc_drop | [4, 2, 0, 4, 4, 1, 2, 2] | 94.0 ± 1.4 | 86.4 ± 5.5 | +3.0 [-1.4, +7.0] |
| decision | bal_acc | [4, 16, 64, 8, 4, 16, 4, 8] | 93.3 ± 2.1 | 86.0 ± 6.5 | +2.6 [-2.2, +6.9] |
| against_label | acc_drop | [16, 8, 8, 4, 16, 8, 8, 4] | 93.3 ± 2.4 | 85.6 ± 6.2 | +2.2 [-1.7, +5.3] |
| against_label | bal_acc | [8, 16, 8, 8, 1, 8, 16, 8] | 94.1 ± 1.7 | 87.2 ± 5.0 | +3.7 [+0.2, +7.0]* |
| random | acc_drop | [64, 64, 64, 64, 64, 64, 64, 64] | 92.0 ± 0.5 | 83.3 ± 1.4 | -0.2 [-0.3, -0.0]* |
| random | bal_acc | [0, 0, 0, 0, 0, 0, 0, 0] | 92.0 ± 0.5 | 83.4 ± 1.4 | +0.0 [+0.0, +0.0] |
| random | one_pair | [2, 2, 2, 2, 2, 2, 2, 2] | 92.0 ± 0.5 | 83.4 ± 1.4 | +0.0 [+0.0, +0.0] |
| decision_balanced | acc_drop | [4, 2, 0, 4, 4, 2, 2, 2] | 94.9 ± 1.3 | 89.9 ± 3.4 | +6.5 [+3.7, +9.1]* |
| decision_balanced | bal_acc | [4, 64, 2, 2, 4, 2, 4, 64] | 93.1 ± 4.7 | 85.9 ± 11.5 | +2.5 [-6.1, +9.1] |
| decision_balanced | one_pair | [2, 2, 2, 2, 2, 2, 2, 2] | 95.5 ± 0.9 | 91.3 ± 2.8 | +7.8 [+5.5, +9.9]* |
| labeled | true_stop_wga | [8, 4, 2, 2, 2, 2, 16, 2] | 96.1 ± 0.4 | 93.1 ± 0.9 | +9.6 [+8.8, +10.3]* |

Top-10 latents per score (seed 0):

- attribution: [1208, 3497, 16315, 16341, 2361, 5812, 8821, 12624, 6903, 15750]
- decision: [3497, 1208, 2938, 9671, 16341, 6042, 14122, 6610, 5286, 977]
- against_label: [2938, 3497, 5286, 16341, 6359, 12624, 1866, 1208, 12221, 11015]
- random: [15400, 6353, 8739, 4685, 12100, 10574, 560, 1436, 4765, 8648]
- decision_balanced: [3497, 1208, 9671, 2938, 5286, 16341, 977, 6042, 9258, 14122]
- labeled: [3497, 1208, 5195, 15496, 5789, 13888, 12460, 15231, 5077, 10043]
