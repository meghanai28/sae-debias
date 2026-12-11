# Label-free latent selection, layer 12 (8 seeds)

Can a score that reads no gender labels find the SAE's gender latents, and does removing its top-k latents (ERM probe kept) raise worst-group accuracy? See src/LLM/latents.py.

Labeled top-2 gender latents per seed: [[11114, 2270], [2270, 11114], [2270, 11114], [11114, 2270], [11114, 2270], [11114, 2270], [2270, 11114], [11114, 2270]].

## 1. Where do the labeled top-2 gender latents rank? (1 = removed first; of 16,384)

| score | rank of gender latent 1 (per seed) | rank of gender latent 2 (per seed) | overlap with labeled top-16 |
|---|---|---|---|
| attribution | median 1 [1, 16239, 16345, 2, 1, 1, 266, 1] | median 21 [1137, 15, 71, 55, 20, 13, 1, 23] | 1.5 ± 0.5 |
| decision | median 1 [1, 44, 48, 1, 1, 1, 50, 1] | median 57 [59, 1, 1, 69, 71, 58, 1, 57] | 2.0 ± 0.0 |
| against_label | median 17 [10, 1375, 1690, 15, 14, 20, 1820, 10] | median 1291 [1405, 10, 9, 1494, 1546, 1632, 20, 1177] | 0.8 ± 0.4 |
| random | median 8865 [9579, 14252, 14475, 2396, 147, 8151, 9874, 4349] | median 7284 [14927, 7063, 7506, 8748, 10553, 2698, 4407, 6543] | 0.0 ± 0.0 |
| labeled | median 1 [1, 1, 1, 1, 1, 1, 1, 1] | median 2 [2, 2, 2, 2, 2, 2, 2, 2] | 16.0 ± 0.0 |

## 2. Test WGA % after removing each score's top-k latents (sweep; reference only)

| score | k=0 | k=1 | k=2 | k=4 | k=8 | k=16 | k=32 | k=64 |
|---|---|---|---|---|---|---|---|---|
| attribution | 81.1 ± 1.3 | 84.7 ± 4.6 | 84.8 ± 5.0 | 83.3 ± 4.8 | 79.8 ± 7.3 | 79.6 ± 7.3 | 73.8 ± 8.8 | 69.4 ± 9.1 |
| decision | 81.1 ± 1.3 | 87.7 ± 0.9 | 84.2 ± 2.1 | 82.8 ± 2.6 | 84.4 ± 2.6 | 85.1 ± 1.8 | 83.9 ± 2.7 | 83.0 ± 3.4 |
| against_label | 81.1 ± 1.3 | 83.7 ± 2.0 | 82.6 ± 2.2 | 82.7 ± 2.1 | 81.4 ± 1.7 | 81.3 ± 4.7 | 84.6 ± 1.7 | 85.3 ± 2.0 |
| random | 81.1 ± 1.3 | 81.0 ± 1.3 | 81.0 ± 1.4 | 81.0 ± 1.4 | 81.0 ± 1.4 | 81.1 ± 1.5 | 81.0 ± 1.5 | 81.3 ± 1.1 |
| labeled | 81.1 ± 1.3 | 85.6 ± 2.8 | 87.7 ± 0.9 | 90.4 ± 0.9 | 90.4 ± 0.9 | 90.3 ± 0.8 | 90.0 ± 1.1 | 89.7 ± 1.4 |

## 3. k chosen on the stop half (label-free rules; the labeled row reads true groups)

| score | rule | k per seed | acc % | WGA % | ΔWGA vs ERM [95% CI] |
|---|---|---|---|---|---|
| erm | – | 0 | 92.1 ± 0.3 | 81.1 ± 1.3 | – |
| attribution | acc_drop | [4, 8, 64, 1, 8, 4, 16, 0] | 91.7 ± 2.3 | 78.5 ± 9.1 | -2.6 [-9.8, +3.1] |
| attribution | bal_acc | [64, 64, 64, 8, 32, 64, 4, 64] | 90.9 ± 2.9 | 75.2 ± 9.8 | -5.9 [-13.3, +1.3] |
| decision | acc_drop | [64, 0, 2, 1, 1, 16, 32, 0] | 93.0 ± 1.1 | 84.8 ± 3.2 | +3.7 [+1.4, +6.0]* |
| decision | bal_acc | [4, 32, 4, 4, 2, 2, 4, 0] | 92.6 ± 0.6 | 82.1 ± 1.7 | +1.0 [-0.7, +2.8] |
| against_label | acc_drop | [64, 32, 32, 64, 8, 64, 64, 8] | 93.0 ± 0.8 | 84.8 ± 2.0 | +3.7 [+2.0, +5.8]* |
| against_label | bal_acc | [16, 64, 4, 16, 16, 32, 64, 4] | 92.8 ± 0.7 | 83.6 ± 3.0 | +2.5 [+0.0, +5.2]* |
| random | acc_drop | [64, 64, 64, 64, 64, 64, 64, 64] | 92.1 ± 0.3 | 81.3 ± 1.1 | +0.3 [-0.1, +0.7] |
| random | bal_acc | [0, 0, 0, 0, 0, 0, 0, 0] | 92.1 ± 0.3 | 81.1 ± 1.3 | +0.0 [+0.0, +0.0] |
| labeled | true_stop_wga | [1, 4, 2, 1, 1, 4, 4, 0] | 94.3 ± 0.9 | 88.2 ± 3.0 | +7.1 [+4.4, +9.6]* |

Top-10 latents per score (seed 0):

- attribution: [11114, 2620, 11234, 15224, 214, 9859, 11087, 9695, 14441, 13782]
- decision: [11114, 5364, 1128, 2620, 12692, 7515, 2009, 9868, 10603, 10379]
- against_label: [2620, 12692, 23, 2009, 5364, 14962, 2230, 1128, 9695, 11114]
- random: [15400, 6353, 8739, 4685, 12100, 10574, 1436, 4765, 8648, 5377]
- labeled: [11114, 2270, 11475, 2542, 7302, 563, 9682, 2164, 10388, 12613]
