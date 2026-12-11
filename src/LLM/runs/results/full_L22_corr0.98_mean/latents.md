# Label-free latent selection, layer 22 (8 seeds)

Can a score that reads no gender labels find the SAE's gender latents, and does removing its top-k latents (ERM probe kept) raise worst-group accuracy? See src/LLM/latents.py.

Labeled top-2 gender latents per seed: [[3497, 1208], [3497, 1208], [3497, 1208], [3497, 1208], [1208, 3497], [3497, 1208], [1208, 3497], [3497, 1208]].

## 1. Where do the labeled top-2 gender latents rank? (1 = removed first)

| score | rank of gender latent 1 (per seed) | rank of gender latent 2 (per seed) | overlap with labeled top-16 |
|---|---|---|---|
| attribution | median 4 [1, 16384, 16309, 1, 8, 1, 1, 16383] | median 3 [16381, 1, 10, 5, 1, 2, 2, 16384] | 2.0 ± 1.4 |
| decision | median 1 [1, 1, 1, 1, 2, 1, 2, 1] | median 2 [2, 2, 2, 2, 1, 3, 1, 2] | 2.2 ± 0.4 |
| against_label | median 13 [13, 13, 15, 13, 13, 25, 13, 14] | median 14 [15, 8, 13, 8, 10, 16, 20, 21] | 1.6 ± 0.5 |
| random | median 9572 [13953, 11823, 10493, 14650, 2004, 3812, 8651, 3887] | median 11461 [11735, 8394, 4449, 16151, 11187, 6264, 13228, 14678] | 0.0 ± 0.0 |
| decision_balanced | median 1 [1, 1, 1, 1, 2, 1, 2, 1] | median 2 [2, 2, 2, 2, 1, 2, 1, 2] | 2.8 ± 0.7 |
| labeled | median 1 [1, 1, 1, 1, 1, 1, 1, 1] | median 2 [2, 2, 2, 2, 2, 2, 2, 2] | 16.0 ± 0.0 |

## 2. Test WGA % after removing each score's top-k latents (sweep; reference only)

| score | k=0 | k=1 | k=2 | k=4 | k=8 | k=16 | k=32 | k=64 |
|---|---|---|---|---|---|---|---|---|
| attribution | 80.2 ± 1.5 | 82.1 ± 4.3 | 84.3 ± 6.6 | 82.9 ± 6.8 | 82.3 ± 7.5 | 78.2 ± 11.4 | 74.3 ± 14.8 | 69.5 ± 19.6 |
| decision | 80.2 ± 1.5 | 86.0 ± 1.8 | 90.0 ± 6.4 | 83.7 ± 3.2 | 85.6 ± 1.3 | 87.2 ± 1.8 | 87.0 ± 1.4 | 85.6 ± 2.7 |
| against_label | 80.2 ± 1.5 | 79.1 ± 2.9 | 80.0 ± 2.1 | 80.3 ± 1.0 | 79.6 ± 2.1 | 87.3 ± 5.2 | 89.3 ± 1.8 | 85.8 ± 1.9 |
| random | 80.2 ± 1.5 | 80.2 ± 1.5 | 80.2 ± 1.5 | 80.2 ± 1.6 | 80.2 ± 1.6 | 80.2 ± 1.5 | 80.3 ± 1.6 | 80.3 ± 1.6 |
| decision_balanced | 80.2 ± 1.5 | 86.0 ± 1.8 | 92.2 ± 0.9 | 90.8 ± 1.4 | 85.8 ± 1.3 | 87.4 ± 1.6 | 87.5 ± 1.6 | 86.8 ± 2.5 |
| labeled | 80.2 ± 1.5 | 84.2 ± 3.4 | 92.2 ± 0.9 | 92.3 ± 0.9 | 92.5 ± 0.8 | 92.9 ± 0.7 | 88.7 ± 1.8 | 88.3 ± 2.1 |

## 3. k chosen on the stop half (label-free rules; the labeled row reads true groups)

| score | rule | k per seed | acc % | WGA % | ΔWGA vs ERM [95% CI] |
|---|---|---|---|---|---|
| erm | – | 0 | 91.3 ± 0.6 | 80.2 ± 1.5 | – |
| attribution | acc_drop | [4, 8, 16, 4, 8, 8, 16, 64] | 92.5 ± 2.4 | 80.3 ± 9.2 | +0.1 [-6.8, +6.8] |
| attribution | bal_acc | [32, 64, 64, 2, 16, 64, 16, 8] | 89.5 ± 5.4 | 71.2 ± 19.6 | -9.0 [-23.8, +4.0] |
| decision | acc_drop | [2, 2, 2, 4, 2, 1, 2, 2] | 95.2 ± 0.7 | 91.6 ± 2.1 | +11.4 [+10.2, +12.5]* |
| decision | bal_acc | [2, 2, 32, 2, 8, 4, 2, 2] | 94.2 ± 1.5 | 89.0 ± 4.1 | +8.8 [+5.7, +11.5]* |
| against_label | acc_drop | [64, 16, 32, 64, 32, 32, 64, 64] | 94.5 ± 0.5 | 88.8 ± 1.8 | +8.7 [+7.2, +10.1]* |
| against_label | bal_acc | [32, 16, 16, 16, 64, 64, 32, 1] | 93.9 ± 1.4 | 87.3 ± 4.5 | +7.2 [+3.5, +10.3]* |
| random | acc_drop | [64, 64, 64, 64, 64, 64, 64, 64] | 91.3 ± 0.6 | 80.3 ± 1.6 | +0.1 [-0.1, +0.4] |
| random | bal_acc | [0, 0, 0, 0, 0, 0, 0, 0] | 91.3 ± 0.6 | 80.2 ± 1.5 | +0.0 [+0.0, +0.0] |
| random | one_pair | [2, 2, 2, 2, 2, 2, 2, 2] | 91.3 ± 0.6 | 80.2 ± 1.5 | +0.0 [+0.0, +0.0] |
| decision_balanced | acc_drop | [4, 4, 4, 4, 4, 2, 4, 2] | 95.1 ± 0.3 | 91.3 ± 0.5 | +11.1 [+10.2, +12.1]* |
| decision_balanced | bal_acc | [2, 2, 32, 2, 16, 4, 2, 2] | 94.6 ± 1.0 | 90.2 ± 2.4 | +10.1 [+8.2, +11.9]* |
| decision_balanced | one_pair | [2, 2, 2, 2, 2, 2, 2, 2] | 95.4 ± 0.4 | 92.2 ± 0.9 | +12.0 [+11.1, +12.9]* |
| labeled | true_stop_wga | [2, 2, 32, 2, 2, 16, 2, 2] | 95.3 ± 0.5 | 92.0 ± 1.4 | +11.8 [+10.5, +13.3]* |

Top-10 latents per score (seed 0):

- attribution: [3497, 9707, 11283, 2938, 6567, 3614, 11937, 4341, 7775, 10795]
- decision: [3497, 1208, 2938, 7961, 6610, 15340, 15621, 9508, 5798, 12221]
- against_label: [6610, 15621, 16341, 2938, 12221, 6567, 11015, 11496, 14919, 4384]
- random: [15400, 6353, 8739, 4685, 12100, 10574, 560, 1436, 4765, 8648]
- decision_balanced: [3497, 1208, 2938, 6610, 7961, 9508, 15340, 5798, 15621, 12221]
- labeled: [3497, 1208, 5195, 15496, 5789, 5077, 13888, 5360, 11994, 15231]
