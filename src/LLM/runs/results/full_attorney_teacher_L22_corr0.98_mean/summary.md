# LLM pilot: full_attorney_teacher_L22_corr0.98_mean

Seeds: [0, 1, 2, 3, 4, 5, 6, 7]. Layer 22, train_corr 0.98, n_train 4000/class, n_cal 2000/class, grouping codes: mean-pooled. SAE: google/gemma-scope-2b-pt-res layer 22, width 16k, average L0 72; on our bios FVE 0.780, mean L0 70.3. Pool fingerprint f27bc0633258.

**How to read.** Task: attorney vs teacher from Bias in Bios bios, with gender as the shortcut
(training and calibration are `train_corr` aligned: male attorneys, female teachers). Test is
balanced over the 4 (profession, gender) groups and the same for every seed. **WGA** = accuracy of
the worst of the 4 groups. Values are mean ± SD over seeds; ΔWGA is vs the unedited ERM probe,
with a paired bootstrap 95% CI over seeds (`*` = CI excludes 0). `label_free` rows read class
labels only. Grouping precision/recall compare the inferred conflicting set with the true one on
the stop half (diagnostic only).

## 1. Unedited ERM probe (is there a shortcut?)

| acc | WGA | aligned acc | conflicting acc | gap (pts) | male attorney | female attorney | male teacher | female teacher |
|---|---|---|---|---|---|---|---|---|
| 87.1 ± 1.0 | 67.0 ± 2.8 | 99.4 ± 0.1 | 74.8 ± 2.0 | 24.6 ± 2.0 | 99.3 ± 0.1 | 82.6 ± 1.5 | 67.0 ± 2.8 | 99.6 ± 0.1 |

ERM mistakes on the score half per seed: [14, 24, 15, 24, 22, 17, 19, 22] (of which conflicting: [5, 9, 7, 7, 12, 8, 5, 11]).

## 2. Grouping quality (stop half; true aligned/conflicting split as the answer key)

| rule | precision % | recall % | AUROC | flagged | truly conflicting |
|---|---|---|---|---|---|
| sae_knn | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.7 ± 0.0 | 0.0 ± 0.0 | 38.9 ± 4.5 |
| sae_knn_dw | 15.2 ± 7.5 | 8.4 ± 5.0 | 0.9 ± 0.0 | 21.8 ± 8.5 | 38.9 ± 4.5 |
| raw_knn | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.7 ± 0.0 | 0.0 ± 0.0 | 38.9 ± 4.5 |
| sae_gmm | 2.1 ± 0.6 | 34.9 ± 5.6 | 0.5 ± 0.0 | 651.5 ± 96.6 | 38.9 ± 4.5 |
| sae_gmm_dw | 5.2 ± 0.5 | 98.6 ± 2.8 | 0.9 ± 0.0 | 734.1 ± 51.6 | 38.9 ± 4.5 |
| raw_gmm | 2.2 ± 0.5 | 43.4 ± 8.5 | 0.5 ± 0.0 | 750.0 ± 71.9 | 38.9 ± 4.5 |
| erm_errors | 44.2 ± 8.3 | 26.0 ± 4.1 | 0.9 ± 0.0 | 23.2 ± 3.8 | 38.9 ± 4.5 |
| sae_knn_conf | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.8 ± 0.0 | 0.0 ± 0.0 | 38.9 ± 4.5 |
| oracle | 100.0 ± 0.0 | 100.0 ± 0.0 | n/a | 38.9 ± 4.5 | 38.9 ± 4.5 |

## 3. DFR on inferred groups (label-free)

| method | supervision | acc % | WGA % | conflicting acc % | ΔWGA vs ERM [95% CI] |
|---|---|---|---|---|---|
| erm | label_free | 87.1 ± 1.0 | 67.0 ± 2.8 | 74.8 ± 2.0 | – |
| dfr[sae_knn] | label_free | 87.6 ± 1.3 | 68.9 ± 4.6 | 75.8 ± 2.6 | +1.8 [-2.0, +5.9] |
| dfr[sae_knn|soft] | label_free | 86.4 ± 1.9 | 65.9 ± 6.8 | 73.7 ± 4.1 | -1.1 [-6.3, +4.4] |
| dfr[sae_knn_dw] | label_free | 88.1 ± 2.0 | 72.2 ± 6.9 | 77.6 ± 4.7 | +5.2 [-1.5, +11.6] |
| dfr[sae_knn_dw|soft] | label_free | 90.2 ± 1.9 | 79.2 ± 6.5 | 82.4 ± 4.6 | +12.1 [+7.0, +17.2]* |
| dfr[raw_knn] | label_free | 87.5 ± 1.4 | 68.6 ± 5.1 | 75.6 ± 2.9 | +1.6 [-2.4, +5.8] |
| dfr[raw_knn|soft] | label_free | 86.6 ± 2.0 | 67.1 ± 7.3 | 74.1 ± 4.2 | +0.1 [-5.7, +6.0] |
| dfr[sae_gmm] | label_free | 87.4 ± 1.1 | 68.3 ± 4.4 | 75.5 ± 2.3 | +1.3 [-2.6, +5.1] |
| dfr[sae_gmm|soft] | label_free | 87.6 ± 1.1 | 69.0 ± 4.3 | 75.9 ± 2.4 | +1.9 [-2.0, +5.9] |
| dfr[sae_gmm_dw] | label_free | 89.8 ± 2.0 | 76.7 ± 6.6 | 80.5 ± 4.3 | +9.7 [+4.5, +14.6]* |
| dfr[sae_gmm_dw|soft] | label_free | 90.5 ± 1.1 | 79.6 ± 3.0 | 82.1 ± 2.5 | +12.6 [+9.1, +15.9]* |
| dfr[raw_gmm] | label_free | 87.5 ± 1.0 | 69.1 ± 3.9 | 75.8 ± 2.1 | +2.0 [-1.0, +5.2] |
| dfr[raw_gmm|soft] | label_free | 87.4 ± 1.1 | 68.8 ± 4.3 | 75.6 ± 2.3 | +1.7 [-1.9, +5.2] |
| dfr[erm_errors] | label_free | 86.7 ± 2.7 | 68.0 ± 8.7 | 75.4 ± 6.1 | +0.9 [-5.8, +7.8] |
| dfr[erm_errors|soft] | label_free | 86.4 ± 2.0 | 68.0 ± 6.6 | 75.2 ± 4.5 | +1.0 [-5.2, +5.4] |
| dfr[sae_knn_conf] | label_free | 87.6 ± 1.6 | 69.0 ± 6.0 | 75.8 ± 3.3 | +2.0 [-2.7, +6.6] |

## 4. LEACE on inferred gender (label-free)

| method | supervision | acc % | WGA % | conflicting acc % | ΔWGA vs ERM [95% CI] |
|---|---|---|---|---|---|
| erm | label_free | 87.1 ± 1.0 | 67.0 ± 2.8 | 74.8 ± 2.0 | – |
| leace[sae_knn] (skipped 8/8) | label_free | 87.1 ± 1.0 | 67.0 ± 2.8 | 74.8 ± 2.0 | +0.0 [+0.0, +0.0] |
| leace[sae_knn_dw] | label_free | 85.0 ± 2.0 | 62.4 ± 5.7 | 71.1 ± 3.9 | -4.7 [-7.0, -1.9]* |
| leace[raw_knn] (skipped 8/8) | label_free | 87.1 ± 1.0 | 67.0 ± 2.8 | 74.8 ± 2.0 | +0.0 [+0.0, +0.0] |
| leace[sae_gmm] | label_free | 86.0 ± 1.0 | 62.9 ± 3.1 | 72.5 ± 2.1 | -4.1 [-6.2, -2.0]* |
| leace[sae_gmm_dw] | label_free | 88.6 ± 1.1 | 71.9 ± 3.1 | 77.9 ± 2.3 | +4.8 [+3.2, +6.5]* |
| leace[raw_gmm] | label_free | 86.3 ± 1.5 | 63.7 ± 5.1 | 73.2 ± 2.9 | -3.3 [-5.8, -1.2]* |
| leace[erm_errors] | label_free | 81.4 ± 4.6 | 60.8 ± 10.5 | 66.3 ± 9.6 | -6.3 [-13.3, +1.2] |
| leace[sae_knn_conf] (skipped 8/8) | label_free | 87.1 ± 1.0 | 67.0 ± 2.8 | 74.8 ± 2.0 | +0.0 [+0.0, +0.0] |

## 5. References (read true groups or gender)

| method | supervision | acc % | WGA % | conflicting acc % | ΔWGA vs ERM [95% CI] |
|---|---|---|---|---|---|
| erm | label_free | 87.1 ± 1.0 | 67.0 ± 2.8 | 74.8 ± 2.0 | – |
| dfr[oracle] | group_labels | 94.6 ± 0.8 | 89.6 ± 1.2 | 92.0 ± 2.2 | +22.5 [+20.8, +24.3]* |
| leace[oracle] | gender_labels | 93.8 ± 0.8 | 89.2 ± 1.8 | 90.2 ± 1.4 | +22.1 [+20.7, +23.4]* |
| leace_gender | gender_labels | 94.2 ± 0.3 | 90.8 ± 0.9 | 91.3 ± 0.7 | +23.7 [+22.1, +25.1]* |
| leace_gender|retrain | gender_labels | 90.7 ± 0.8 | 77.8 ± 2.8 | 82.9 ± 1.7 | +10.8 [+9.9, +11.6]* |
| sae_gender_oracle | gender_labels | 94.2 ± 0.5 | 89.1 ± 1.2 | 90.6 ± 0.9 | +22.0 [+19.8, +24.3]* |
| sae_gender_oracle|retrain | gender_labels | 90.2 ± 0.9 | 76.5 ± 2.2 | 81.3 ± 1.7 | +9.5 [+8.0, +11.1]* |

## 6. Diagnostics (true groups used only to choose C, or the 2x2 cell)

| method | supervision | acc % | WGA % | conflicting acc % | ΔWGA vs ERM [95% CI] |
|---|---|---|---|---|---|
| erm | label_free | 87.1 ± 1.0 | 67.0 ± 2.8 | 74.8 ± 2.0 | – |
| dfr[sae_knn|select=true] | group_labels_selection | 92.0 ± 0.5 | 83.7 ± 0.6 | 85.6 ± 1.0 | +16.7 [+14.6, +18.5]* |
| dfr[sae_knn_dw|select=true] | group_labels_selection | 89.7 ± 1.8 | 78.3 ± 6.5 | 81.5 ± 4.3 | +11.3 [+6.9, +15.3]* |
| dfr[raw_knn|select=true] | group_labels_selection | 91.9 ± 0.5 | 83.7 ± 0.6 | 85.5 ± 1.0 | +16.7 [+14.5, +18.5]* |
| dfr[sae_gmm|select=true] | group_labels_selection | 92.3 ± 0.4 | 83.9 ± 0.7 | 86.4 ± 0.9 | +16.9 [+14.9, +18.7]* |
| dfr[sae_gmm_dw|select=true] | group_labels_selection | 92.4 ± 0.6 | 84.1 ± 0.7 | 86.6 ± 1.3 | +17.1 [+15.0, +19.0]* |
| dfr[raw_gmm|select=true] | group_labels_selection | 91.4 ± 1.5 | 81.7 ± 3.9 | 84.5 ± 3.5 | +14.6 [+12.2, +17.1]* |
| dfr[erm_errors|select=true] | group_labels_selection | 86.4 ± 2.1 | 68.0 ± 7.7 | 75.2 ± 5.1 | +1.0 [-5.2, +6.4] |
| dfr[sae_knn_conf|select=true] | group_labels_selection | 91.5 ± 1.0 | 82.5 ± 2.7 | 84.6 ± 2.2 | +15.5 [+13.0, +17.8]* |
| dfr[oracle|select=sae_knn] | group_labels | 90.7 ± 0.9 | 78.6 ± 3.9 | 82.5 ± 2.0 | +11.6 [+8.1, +14.9]* |

## 7. Labeled SAE oracle: ablate the k most gender-separating latents (ERM probe kept)

| k | test acc % | test WGA % |
|---|---|---|
| 1 | 88.7 ± 0.9 | 66.1 ± 3.0 |
| 2 | 93.5 ± 2.0 | 86.2 ± 8.0 |
| 4 | 94.2 ± 0.5 | 89.0 ± 1.4 |
| 8 | 94.2 ± 0.5 | 89.2 ± 1.3 |
| 16 | 94.2 ± 0.5 | 89.2 ± 1.4 |
| 32 | 94.2 ± 0.4 | 89.2 ± 1.4 |
| 64 | 94.0 ± 0.5 | 89.0 ± 1.5 |

Top gender latents (seed 0; look them up on Neuronpedia, gemma-2-2b, layer 22 residual, 16k): 3497, 1208, 5195, 15496, 5789, 13888, 5360, 11994, 15231, 5077
