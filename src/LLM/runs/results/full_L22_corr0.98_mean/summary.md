# LLM pilot: full_L22_corr0.98_mean

Seeds: [0, 1, 2, 3, 4, 5, 6, 7]. Layer 22, train_corr 0.98, n_train 4000/class, n_cal 2000/class, grouping codes: mean-pooled. SAE: google/gemma-scope-2b-pt-res layer 22, width 16k, average L0 72; on our bios FVE 0.735, mean L0 76.8. Pool fingerprint cb8d9cb25c11.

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
| 91.3 ± 0.6 | 80.2 ± 1.5 | 99.3 ± 0.1 | 83.2 ± 1.2 | 16.1 ± 1.2 | 99.0 ± 0.3 | 80.2 ± 1.5 | 86.3 ± 1.7 | 99.6 ± 0.3 |

ERM mistakes on the score half per seed: [14, 24, 25, 9, 13, 11, 12, 10] (of which conflicting: [8, 8, 10, 4, 6, 7, 7, 2]).

## 2. Grouping quality (stop half; true aligned/conflicting split as the answer key)

| rule | precision % | recall % | AUROC | flagged | truly conflicting |
|---|---|---|---|---|---|
| sae_knn | 6.2 ± 4.6 | 4.2 ± 2.4 | 0.6 ± 0.0 | 34.6 ± 22.0 | 43.2 ± 2.9 |
| sae_knn_dw | 34.0 ± 12.9 | 16.4 ± 6.7 | 0.9 ± 0.0 | 21.5 ± 8.2 | 43.2 ± 2.9 |
| raw_knn | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.6 ± 0.0 | 0.0 ± 0.0 | 43.2 ± 2.9 |
| sae_gmm | 2.2 ± 0.4 | 36.5 ± 11.0 | 0.5 ± 0.0 | 726.6 ± 185.6 | 43.2 ± 2.9 |
| sae_gmm_dw | 2.0 ± 1.1 | 37.9 ± 20.8 | 0.5 ± 0.2 | 817.4 ± 76.3 | 43.2 ± 2.9 |
| raw_gmm | 2.1 ± 0.4 | 39.7 ± 9.8 | 0.5 ± 0.1 | 840.1 ± 151.0 | 43.2 ± 2.9 |
| erm_errors | 50.7 ± 8.9 | 21.0 ± 4.4 | 0.9 ± 0.0 | 17.9 ± 1.8 | 43.2 ± 2.9 |
| sae_knn_conf | 21.2 ± 9.6 | 13.2 ± 2.9 | 0.8 ± 0.0 | 34.6 ± 22.0 | 43.2 ± 2.9 |
| oracle | 100.0 ± 0.0 | 100.0 ± 0.0 | n/a | 43.2 ± 2.9 | 43.2 ± 2.9 |

## 3. DFR on inferred groups (label-free)

| method | supervision | acc % | WGA % | conflicting acc % | ΔWGA vs ERM [95% CI] |
|---|---|---|---|---|---|
| erm | label_free | 91.3 ± 0.6 | 80.2 ± 1.5 | 83.2 ± 1.2 | – |
| dfr[sae_knn] | label_free | 90.7 ± 1.0 | 77.9 ± 2.7 | 82.9 ± 2.7 | -2.2 [-4.5, +0.6] |
| dfr[sae_knn|soft] | label_free | 89.8 ± 1.0 | 76.2 ± 2.3 | 80.6 ± 2.2 | -3.9 [-6.0, -1.5]* |
| dfr[sae_knn_dw] | label_free | 91.6 ± 1.2 | 80.3 ± 3.3 | 84.9 ± 3.1 | +0.1 [-2.4, +2.8] |
| dfr[sae_knn_dw|soft] | label_free | 91.6 ± 0.8 | 79.8 ± 2.7 | 85.3 ± 1.9 | -0.4 [-2.7, +1.9] |
| dfr[raw_knn] | label_free | 90.4 ± 0.9 | 79.6 ± 1.8 | 81.6 ± 1.6 | -0.6 [-2.2, +1.1] |
| dfr[raw_knn|soft] | label_free | 88.9 ± 0.9 | 75.2 ± 2.9 | 78.7 ± 1.8 | -4.9 [-7.0, -2.7]* |
| dfr[sae_gmm] | label_free | 90.2 ± 0.8 | 78.7 ± 2.2 | 81.3 ± 1.7 | -1.5 [-3.1, +0.4] |
| dfr[sae_gmm|soft] | label_free | 90.1 ± 1.4 | 78.5 ± 3.1 | 81.2 ± 2.6 | -1.7 [-3.9, +0.4] |
| dfr[sae_gmm_dw] | label_free | 90.6 ± 1.1 | 80.2 ± 2.6 | 82.0 ± 2.1 | +0.0 [-1.8, +1.7] |
| dfr[sae_gmm_dw|soft] | label_free | 90.8 ± 1.1 | 80.6 ± 2.6 | 82.4 ± 2.1 | +0.4 [-1.4, +2.5] |
| dfr[raw_gmm] | label_free | 90.4 ± 0.6 | 78.7 ± 1.6 | 81.5 ± 1.2 | -1.4 [-2.7, -0.1]* |
| dfr[raw_gmm|soft] | label_free | 90.1 ± 0.8 | 78.2 ± 2.2 | 81.1 ± 1.6 | -2.0 [-3.5, -0.3]* |
| dfr[erm_errors] | label_free | 89.3 ± 1.6 | 77.9 ± 6.4 | 80.8 ± 4.3 | -2.3 [-7.2, +3.0] |
| dfr[erm_errors|soft] | label_free | 88.8 ± 1.7 | 76.4 ± 6.0 | 79.6 ± 3.9 | -3.8 [-8.2, +0.9] |
| dfr[sae_knn_conf] | label_free | 90.0 ± 0.8 | 73.2 ± 2.5 | 83.0 ± 1.7 | -6.9 [-8.4, -4.5]* |

## 4. LEACE on inferred gender (label-free)

| method | supervision | acc % | WGA % | conflicting acc % | ΔWGA vs ERM [95% CI] |
|---|---|---|---|---|---|
| erm | label_free | 91.3 ± 0.6 | 80.2 ± 1.5 | 83.2 ± 1.2 | – |
| leace[sae_knn] (skipped 8/8) | label_free | 91.3 ± 0.6 | 80.2 ± 1.5 | 83.2 ± 1.2 | +0.0 [+0.0, +0.0] |
| leace[sae_knn_dw] (skipped 8/8) | label_free | 91.3 ± 0.6 | 80.2 ± 1.5 | 83.2 ± 1.2 | +0.0 [+0.0, +0.0] |
| leace[raw_knn] (skipped 8/8) | label_free | 91.3 ± 0.6 | 80.2 ± 1.5 | 83.2 ± 1.2 | +0.0 [+0.0, +0.0] |
| leace[sae_gmm] | label_free | 90.9 ± 1.1 | 77.8 ± 4.0 | 82.4 ± 2.2 | -2.4 [-5.0, -0.1]* |
| leace[sae_gmm_dw] | label_free | 91.1 ± 0.5 | 80.0 ± 0.9 | 83.0 ± 1.1 | -0.2 [-1.2, +0.7] |
| leace[raw_gmm] | label_free | 91.1 ± 1.1 | 78.9 ± 3.8 | 83.0 ± 2.0 | -1.3 [-3.6, +0.7] |
| leace[erm_errors] | label_free | 84.2 ± 3.8 | 63.3 ± 11.5 | 71.2 ± 7.1 | -16.9 [-25.0, -8.3]* |
| leace[sae_knn_conf] (skipped 8/8) | label_free | 91.3 ± 0.6 | 80.2 ± 1.5 | 83.2 ± 1.2 | +0.0 [+0.0, +0.0] |

## 5. References (read true groups or gender)

| method | supervision | acc % | WGA % | conflicting acc % | ΔWGA vs ERM [95% CI] |
|---|---|---|---|---|---|
| erm | label_free | 91.3 ± 0.6 | 80.2 ± 1.5 | 83.2 ± 1.2 | – |
| dfr[oracle] | group_labels | 94.5 ± 0.6 | 90.8 ± 2.3 | 91.6 ± 1.9 | +10.6 [+8.5, +12.6]* |
| leace[oracle] | gender_labels | 95.6 ± 0.4 | 92.9 ± 1.1 | 94.1 ± 1.1 | +12.8 [+11.5, +13.8]* |
| leace_gender | gender_labels | 95.8 ± 0.3 | 93.5 ± 0.8 | 94.5 ± 0.8 | +13.3 [+12.1, +14.5]* |
| leace_gender|retrain | gender_labels | 94.4 ± 0.2 | 88.4 ± 0.8 | 90.1 ± 0.4 | +8.2 [+6.9, +9.4]* |
| sae_gender_oracle | gender_labels | 95.3 ± 0.5 | 92.0 ± 1.4 | 92.8 ± 0.7 | +11.8 [+10.5, +13.3]* |
| sae_gender_oracle|retrain | gender_labels | 93.7 ± 0.5 | 86.1 ± 1.6 | 88.7 ± 1.0 | +6.0 [+5.0, +7.1]* |

## 6. Diagnostics (true groups used only to choose C, or the 2x2 cell)

| method | supervision | acc % | WGA % | conflicting acc % | ΔWGA vs ERM [95% CI] |
|---|---|---|---|---|---|
| erm | label_free | 91.3 ± 0.6 | 80.2 ± 1.5 | 83.2 ± 1.2 | – |
| dfr[sae_knn|select=true] | group_labels_selection | 91.4 ± 0.9 | 79.5 ± 2.7 | 84.7 ± 2.2 | -0.7 [-3.0, +1.9] |
| dfr[sae_knn_dw|select=true] | group_labels_selection | 91.6 ± 1.4 | 80.1 ± 3.2 | 84.6 ± 3.1 | -0.1 [-2.7, +2.6] |
| dfr[raw_knn|select=true] | group_labels_selection | 92.1 ± 0.8 | 83.2 ± 2.3 | 85.3 ± 2.0 | +3.0 [+0.9, +5.1]* |
| dfr[sae_gmm|select=true] | group_labels_selection | 91.4 ± 1.0 | 81.6 ± 3.0 | 84.0 ± 2.1 | +1.5 [-0.7, +4.1] |
| dfr[sae_gmm_dw|select=true] | group_labels_selection | 92.1 ± 1.0 | 84.1 ± 2.5 | 85.4 ± 2.2 | +4.0 [+1.8, +6.1]* |
| dfr[raw_gmm|select=true] | group_labels_selection | 91.5 ± 0.7 | 81.7 ± 1.7 | 84.0 ± 1.5 | +1.5 [+0.3, +2.8]* |
| dfr[erm_errors|select=true] | group_labels_selection | 89.7 ± 1.4 | 78.7 ± 5.7 | 81.6 ± 3.9 | -1.4 [-5.8, +3.6] |
| dfr[sae_knn_conf|select=true] | group_labels_selection | 89.8 ± 0.8 | 73.7 ± 2.6 | 81.5 ± 1.9 | -6.5 [-7.9, -4.1]* |
| dfr[oracle|select=sae_knn] | group_labels | 93.7 ± 1.2 | 88.6 ± 3.6 | 89.6 ± 3.2 | +8.4 [+5.5, +11.6]* |

## 7. Labeled SAE oracle: ablate the k most gender-separating latents (ERM probe kept)

| k | test acc % | test WGA % |
|---|---|---|
| 1 | 93.5 ± 0.8 | 84.2 ± 3.4 |
| 2 | 95.4 ± 0.4 | 92.2 ± 0.9 |
| 4 | 95.4 ± 0.4 | 92.3 ± 0.9 |
| 8 | 95.4 ± 0.4 | 92.5 ± 0.8 |
| 16 | 95.6 ± 0.3 | 92.9 ± 0.7 |
| 32 | 94.1 ± 0.6 | 88.7 ± 1.8 |
| 64 | 93.9 ± 0.7 | 88.3 ± 2.1 |

Top gender latents (seed 0; look them up on Neuronpedia, gemma-2-2b, layer 22 residual, 16k): 3497, 1208, 5195, 15496, 5789, 5077, 13888, 5360, 11994, 15231
