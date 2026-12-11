# Label-free latent selection, Phase 1 Colored MNIST, CNN hidden layer (512-latent Top-k SAE) (8 seeds)

Can a score that reads no color labels find the SAE's color latents, and does removing its top-k latents (ERM probe kept) raise worst-group accuracy? See src/LLM/latents.py.

Labeled top-2 color latents per seed: [[340, 120], [223, 338], [227, 198], [459, 506], [85, 404], [265, 120], [273, 300], [172, 48]].

## 1. Where do the labeled top-2 color latents rank? (1 = removed first)

| score | rank of color latent 1 (per seed) | rank of color latent 2 (per seed) | overlap with labeled top-16 |
|---|---|---|---|
| attribution | median 31 [8, 1, 448, 492, 2, 480, 19, 44] | median 35 [505, 325, 37, 33, 5, 2, 469, 6] | 3.9 ± 1.5 |
| decision | median 38 [42, 14, 210, 37, 7, 26, 40, 44] | median 48 [16, 187, 49, 14, 66, 16, 99, 47] | 1.9 ± 0.9 |
| against_label | median 96 [94, 86, 165, 2, 58, 98, 157, 124] | median 102 [92, 76, 146, 109, 144, 122, 33, 95] | 2.1 ± 1.1 |
| random | median 154 [177, 132, 110, 354, 195, 302, 72, 49] | median 189 [240, 161, 292, 133, 275, 88, 218, 29] | 0.6 ± 0.7 |
| labeled | median 1 [1, 1, 1, 1, 1, 1, 1, 1] | median 2 [2, 2, 2, 2, 2, 2, 2, 2] | 16.0 ± 0.0 |

## 2. Test WGA % after removing each score's top-k latents (sweep; reference only)

| score | k=0 | k=1 | k=2 | k=4 | k=8 | k=16 | k=32 | k=64 |
|---|---|---|---|---|---|---|---|---|
| attribution | 28.8 ± 14.1 | 32.5 ± 16.2 | 33.3 ± 14.7 | 33.7 ± 15.6 | 33.2 ± 14.6 | 36.7 ± 11.4 | 27.3 ± 13.4 | 13.9 ± 13.4 |
| decision | 28.8 ± 14.1 | 22.9 ± 15.0 | 23.2 ± 15.4 | 19.3 ± 16.0 | 4.2 ± 3.7 | 4.1 ± 4.9 | 1.1 ± 1.6 | 0.4 ± 1.0 |
| against_label | 28.8 ± 14.1 | 25.9 ± 14.3 | 24.5 ± 14.5 | 17.8 ± 12.7 | 14.5 ± 12.7 | 11.3 ± 14.6 | 5.5 ± 10.2 | 0.6 ± 1.0 |
| random | 28.8 ± 14.1 | 27.6 ± 13.1 | 27.6 ± 13.1 | 27.6 ± 13.1 | 27.1 ± 12.8 | 25.9 ± 12.5 | 18.0 ± 15.1 | 12.3 ± 13.0 |
| labeled | 28.8 ± 14.1 | 31.0 ± 16.6 | 31.0 ± 14.5 | 29.1 ± 13.8 | 30.1 ± 13.6 | 30.3 ± 17.6 | 24.4 ± 13.9 | 20.5 ± 16.7 |

## 3. k chosen on the stop half (label-free rules; the labeled row reads true groups)

| score | rule | k per seed | acc % | WGA % | ΔWGA vs ERM [95% CI] |
|---|---|---|---|---|---|
| erm | – | 0 | 86.7 ± 2.0 | 28.8 ± 14.1 | – |
| attribution | acc_drop | [32, 64, 16, 32, 8, 16, 16, 32] | 87.6 ± 1.6 | 35.7 ± 10.9 | +7.0 [-4.9, +19.6] |
| attribution | bal_acc | [16, 32, 32, 16, 64, 64, 32, 16] | 84.5 ± 5.1 | 25.9 ± 19.7 | -2.9 [-20.9, +15.9] |
| decision | acc_drop | [8, 16, 8, 16, 8, 2, 8, 8] | 84.3 ± 1.9 | 5.0 ± 4.7 | -23.8 [-34.5, -12.5]* |
| decision | bal_acc | [8, 0, 2, 16, 1, 1, 0, 32] | 84.8 ± 2.5 | 16.1 ± 14.9 | -12.7 [-26.4, -1.9]* |
| against_label | acc_drop | [64, 64, 32, 64, 32, 4, 32, 16] | 80.8 ± 3.5 | 8.1 ± 13.7 | -20.6 [-32.2, -8.4]* |
| against_label | bal_acc | [4, 0, 64, 64, 4, 16, 64, 64] | 80.3 ± 6.3 | 5.2 ± 12.7 | -23.5 [-34.3, -11.7]* |
| random | acc_drop | [64, 64, 64, 64, 64, 64, 64, 32] | 84.6 ± 2.6 | 12.6 ± 12.8 | -16.2 [-25.4, -7.2]* |
| random | bal_acc | [32, 64, 64, 32, 64, 16, 0, 32] | 85.3 ± 2.1 | 17.6 ± 13.1 | -11.2 [-20.7, -3.2]* |
| labeled | true_stop_balanced | [1, 8, 0, 16, 4, 8, 4, 4] | 88.0 ± 2.0 | 32.4 ± 14.6 | +3.7 [-1.8, +9.5] |

Top-10 latents per score (seed 0):

- attribution: [111, 502, 127, 23, 135, 188, 168, 340, 462, 235]
- decision: [111, 233, 55, 41, 405, 151, 23, 430, 462, 381]
- against_label: [405, 233, 504, 111, 179, 206, 199, 99, 132, 50]
- random: [1, 180, 141, 135, 198, 162, 72, 375, 500, 412]
- labeled: [340, 120, 110, 8, 371, 222, 203, 55, 204, 143]
