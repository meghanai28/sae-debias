# LLM pilot: smoke_L22_corr0.9_mean

Seeds: [0, 1, 2, 3, 4, 5, 6, 7]. Layer 22, train_corr 0.9, n_train 150/class, n_cal 100/class, grouping codes: mean-pooled. SAE: google/gemma-scope-2b-pt-res layer 22, width 16k, average L0 72; on our bios FVE 0.738, mean L0 76.4. Pool fingerprint 1598f89308b0.

**How to read.** Task: professor vs nurse from Bias in Bios bios, with gender as the shortcut
(training and calibration are `train_corr` aligned: male professors, female nurses). Test is
balanced over the 4 (profession, gender) groups and the same for every seed. **WGA** = accuracy of
the worst of the 4 groups. Values are mean ± SD over seeds; ΔWGA is vs the unedited ERM probe,
with a paired bootstrap 95% CI over seeds (`*` = CI excludes 0). `label_free` rows read class
labels only. Grouping precision/recall compare the inferred conflicting set with the true one on
the stop half (diagnostic only).

## 1. Unedited ERM probe (is there a shortcut?)

| acc | WGA | aligned acc | conflicting acc | gap (pts) | male professor | female professor | male nurse | female nurse |
|---|---|---|---|---|---|---|---|---|
| 93.6 ± 0.7 | 86.0 ± 2.6 | 98.0 ± 0.4 | 89.2 ± 1.3 | 8.9 ± 1.2 | 98.1 ± 0.6 | 86.5 ± 3.2 | 91.9 ± 1.5 | 97.9 ± 0.7 |

ERM mistakes on the score half per seed: [3, 1, 3, 2, 1, 2, 4, 4] (of which conflicting: [1, 1, 2, 1, 0, 1, 2, 4]).

## 2. Grouping quality (stop half; true aligned/conflicting split as the answer key)

| rule | precision % | recall % | AUROC | flagged | truly conflicting |
|---|---|---|---|---|---|
| sae_knn | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.6 ± 0.1 | 0.2 ± 0.7 | 9.1 ± 2.2 |
| sae_knn_dw | 19.6 ± 34.4 | 6.9 ± 10.0 | 0.8 ± 0.1 | 3.5 ± 4.9 | 9.1 ± 2.2 |
| raw_knn | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.6 ± 0.1 | 0.0 ± 0.0 | 9.1 ± 2.2 |
| sae_gmm | 8.4 ± 3.4 | 36.7 ± 18.4 | 0.5 ± 0.1 | 38.8 ± 14.0 | 9.1 ± 2.2 |
| sae_gmm_dw | 8.3 ± 5.8 | 30.3 ± 19.1 | 0.5 ± 0.1 | 33.2 ± 8.7 | 9.1 ± 2.2 |
| raw_gmm | 9.2 ± 4.6 | 37.2 ± 21.4 | 0.5 ± 0.1 | 36.9 ± 9.3 | 9.1 ± 2.2 |
| erm_errors | 27.1 ± 21.9 | 8.2 ± 8.1 | 0.8 ± 0.0 | 2.4 ± 1.1 | 9.1 ± 2.2 |
| sae_knn_conf | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.8 ± 0.0 | 0.2 ± 0.7 | 9.1 ± 2.2 |
| oracle | 100.0 ± 0.0 | 100.0 ± 0.0 | n/a | 9.1 ± 2.2 | 9.1 ± 2.2 |

## 3. DFR on inferred groups (label-free)

| method | supervision | acc % | WGA % | conflicting acc % | ΔWGA vs ERM [95% CI] |
|---|---|---|---|---|---|
| erm | label_free | 93.6 ± 0.7 | 86.0 ± 2.6 | 89.2 ± 1.3 | – |
| dfr[sae_knn] | label_free | 91.6 ± 1.6 | 83.1 ± 4.7 | 87.1 ± 2.9 | -2.9 [-7.1, +0.8] |
| dfr[sae_knn|soft] | label_free | 90.5 ± 3.2 | 81.5 ± 7.2 | 85.9 ± 4.4 | -4.6 [-9.6, +0.8] |
| dfr[sae_knn_dw] | label_free | 91.5 ± 1.7 | 82.9 ± 4.5 | 86.8 ± 3.2 | -3.1 [-7.3, +0.6] |
| dfr[sae_knn_dw|soft] | label_free | 90.6 ± 4.2 | 82.5 ± 9.5 | 87.2 ± 4.8 | -3.5 [-10.0, +2.5] |
| dfr[raw_knn] | label_free | 91.1 ± 1.5 | 83.1 ± 4.7 | 86.8 ± 3.1 | -2.9 [-7.5, +0.8] |
| dfr[raw_knn|soft] | label_free | 91.6 ± 2.0 | 83.3 ± 4.9 | 87.1 ± 3.5 | -2.7 [-7.7, +1.0] |
| dfr[sae_gmm] | label_free | 91.5 ± 2.4 | 83.8 ± 5.3 | 87.2 ± 3.8 | -2.3 [-6.7, +1.7] |
| dfr[sae_gmm|soft] | label_free | 91.2 ± 2.6 | 82.9 ± 5.5 | 87.0 ± 3.9 | -3.1 [-7.5, +0.8] |
| dfr[sae_gmm_dw] | label_free | 91.7 ± 1.8 | 84.4 ± 5.0 | 87.9 ± 3.3 | -1.7 [-6.7, +2.7] |
| dfr[sae_gmm_dw|soft] | label_free | 91.9 ± 2.0 | 84.4 ± 5.2 | 87.8 ± 3.4 | -1.7 [-6.5, +2.9] |
| dfr[raw_gmm] | label_free | 91.3 ± 2.1 | 82.5 ± 6.7 | 86.9 ± 3.5 | -3.5 [-8.3, +1.0] |
| dfr[raw_gmm|soft] | label_free | 91.6 ± 2.2 | 83.8 ± 5.9 | 87.6 ± 3.5 | -2.3 [-7.5, +2.1] |
| dfr[erm_errors] | label_free | 85.4 ± 10.7 | 74.6 ± 17.8 | 79.6 ± 14.7 | -11.5 [-24.0, -0.6]* |
| dfr[erm_errors|soft] | label_free | 84.0 ± 6.5 | 71.5 ± 11.8 | 78.9 ± 7.4 | -14.6 [-23.3, -6.2]* |
| dfr[sae_knn_conf] | label_free | 91.6 ± 1.6 | 83.7 ± 5.3 | 87.3 ± 2.8 | -2.3 [-7.3, +2.1] |

## 4. LEACE on inferred gender (label-free)

| method | supervision | acc % | WGA % | conflicting acc % | ΔWGA vs ERM [95% CI] |
|---|---|---|---|---|---|
| erm | label_free | 93.6 ± 0.7 | 86.0 ± 2.6 | 89.2 ± 1.3 | – |
| leace[sae_knn] (skipped 8/8) | label_free | 93.6 ± 0.7 | 86.0 ± 2.6 | 89.2 ± 1.3 | +0.0 [+0.0, +0.0] |
| leace[sae_knn_dw] (skipped 8/8) | label_free | 93.6 ± 0.7 | 86.0 ± 2.6 | 89.2 ± 1.3 | +0.0 [+0.0, +0.0] |
| leace[raw_knn] (skipped 8/8) | label_free | 93.6 ± 0.7 | 86.0 ± 2.6 | 89.2 ± 1.3 | +0.0 [+0.0, +0.0] |
| leace[sae_gmm] (skipped 1/8) | label_free | 93.6 ± 0.8 | 85.6 ± 3.2 | 89.3 ± 1.4 | -0.4 [-2.1, +1.7] |
| leace[sae_gmm_dw] (skipped 1/8) | label_free | 93.7 ± 0.8 | 86.5 ± 2.9 | 89.4 ± 1.5 | +0.4 [-1.5, +2.1] |
| leace[raw_gmm] | label_free | 93.3 ± 0.2 | 85.2 ± 1.8 | 88.9 ± 0.4 | -0.8 [-2.1, +0.6] |
| leace[erm_errors] (skipped 7/8) | label_free | 93.4 ± 0.8 | 85.2 ± 3.7 | 89.0 ± 1.4 | -0.8 [-2.5, +0.0] |
| leace[sae_knn_conf] (skipped 8/8) | label_free | 93.6 ± 0.7 | 86.0 ± 2.6 | 89.2 ± 1.3 | +0.0 [+0.0, +0.0] |

## 5. References (read true groups or gender)

| method | supervision | acc % | WGA % | conflicting acc % | ΔWGA vs ERM [95% CI] |
|---|---|---|---|---|---|
| erm | label_free | 93.6 ± 0.7 | 86.0 ± 2.6 | 89.2 ± 1.3 | – |
| dfr[oracle] | group_labels | 93.2 ± 1.7 | 87.9 ± 3.6 | 90.6 ± 3.0 | +1.9 [-1.2, +5.0] |
| leace[oracle] | gender_labels | 94.8 ± 0.8 | 89.8 ± 2.4 | 92.1 ± 1.7 | +3.7 [+1.7, +6.0]* |
| leace_gender | gender_labels | 95.4 ± 0.7 | 91.5 ± 2.1 | 93.5 ± 1.5 | +5.4 [+4.0, +6.7]* |
| leace_gender|retrain | gender_labels | 94.9 ± 0.7 | 90.0 ± 2.5 | 92.5 ± 1.3 | +4.0 [+2.1, +5.4]* |
| sae_gender_oracle | gender_labels | 94.3 ± 0.8 | 86.9 ± 3.4 | 90.7 ± 1.5 | +0.8 [+0.0, +2.1] |
| sae_gender_oracle|retrain | gender_labels | 94.7 ± 0.7 | 89.4 ± 2.2 | 91.6 ± 1.3 | +3.3 [+2.5, +4.2]* |

## 6. Diagnostics (true groups used only to choose C, or the 2x2 cell)

| method | supervision | acc % | WGA % | conflicting acc % | ΔWGA vs ERM [95% CI] |
|---|---|---|---|---|---|
| erm | label_free | 93.6 ± 0.7 | 86.0 ± 2.6 | 89.2 ± 1.3 | – |
| dfr[sae_knn|select=true] | group_labels_selection | 91.1 ± 1.7 | 81.9 ± 5.7 | 86.5 ± 3.0 | -4.2 [-8.5, -0.2]* |
| dfr[sae_knn_dw|select=true] | group_labels_selection | 91.8 ± 1.5 | 83.5 ± 4.2 | 87.3 ± 2.6 | -2.5 [-6.7, +1.0] |
| dfr[raw_knn|select=true] | group_labels_selection | 91.4 ± 1.6 | 83.8 ± 4.4 | 87.1 ± 3.0 | -2.3 [-6.9, +1.7] |
| dfr[sae_gmm|select=true] | group_labels_selection | 91.0 ± 2.5 | 83.3 ± 5.4 | 87.0 ± 4.0 | -2.7 [-7.1, +1.3] |
| dfr[sae_gmm_dw|select=true] | group_labels_selection | 91.5 ± 1.8 | 84.2 ± 5.6 | 87.8 ± 3.5 | -1.9 [-7.3, +3.1] |
| dfr[raw_gmm|select=true] | group_labels_selection | 91.6 ± 1.7 | 82.9 ± 5.3 | 87.1 ± 3.3 | -3.1 [-8.1, +1.0] |
| dfr[erm_errors|select=true] | group_labels_selection | 89.9 ± 3.8 | 80.8 ± 10.1 | 84.9 ± 6.9 | -5.2 [-12.7, +1.9] |
| dfr[sae_knn_conf|select=true] | group_labels_selection | 91.7 ± 1.4 | 84.0 ± 4.0 | 87.3 ± 2.5 | -2.1 [-6.2, +1.7] |
| dfr[oracle|select=sae_knn] | group_labels | 92.8 ± 1.5 | 87.5 ± 3.3 | 90.3 ± 2.8 | +1.5 [-1.7, +4.6] |

## 7. Labeled SAE oracle: ablate the k most gender-separating latents (ERM probe kept)

| k | test acc % | test WGA % |
|---|---|---|
| 1 | 94.2 ± 0.8 | 86.5 ± 3.2 |
| 2 | 95.1 ± 0.6 | 90.2 ± 2.3 |
| 4 | 95.5 ± 0.6 | 92.1 ± 1.8 |
| 8 | 95.5 ± 0.6 | 92.1 ± 1.8 |
| 16 | 95.7 ± 0.6 | 92.7 ± 1.4 |
| 32 | 95.5 ± 0.8 | 92.5 ± 1.4 |
| 64 | 95.4 ± 0.8 | 92.3 ± 1.4 |

Top gender latents (seed 0; look them up on Neuronpedia, gemma-2-2b, layer 22 residual, 16k): 1208, 3497, 5789, 15496, 5195, 10043, 5077, 13888, 15257, 12460
