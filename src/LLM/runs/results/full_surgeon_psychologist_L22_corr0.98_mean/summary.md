# LLM pilot: full_surgeon_psychologist_L22_corr0.98_mean

Seeds: [0, 1, 2, 3, 4, 5, 6, 7]. Layer 22, train_corr 0.98, n_train 4000/class, n_cal 2000/class, grouping codes: mean-pooled. SAE: google/gemma-scope-2b-pt-res layer 22, width 16k, average L0 72; on our bios FVE 0.739, mean L0 75.4. Pool fingerprint d7fb2c944ce3.

**How to read.** Task: surgeon vs psychologist from Bias in Bios bios, with gender as the shortcut
(training and calibration are `train_corr` aligned: male surgeons, female psychologists). Test is
balanced over the 4 (profession, gender) groups and the same for every seed. **WGA** = accuracy of
the worst of the 4 groups. Values are mean ± SD over seeds; ΔWGA is vs the unedited ERM probe,
with a paired bootstrap 95% CI over seeds (`*` = CI excludes 0). `label_free` rows read class
labels only. Grouping precision/recall compare the inferred conflicting set with the true one on
the stop half (diagnostic only).

## 1. Unedited ERM probe (is there a shortcut?)

| acc | WGA | aligned acc | conflicting acc | gap (pts) | male surgeon | female surgeon | male psychologist | female psychologist |
|---|---|---|---|---|---|---|---|---|
| 92.0 ± 0.5 | 83.4 ± 1.4 | 99.4 ± 0.2 | 84.6 ± 1.1 | 14.8 ± 1.2 | 99.3 ± 0.4 | 85.8 ± 1.1 | 83.4 ± 1.4 | 99.4 ± 0.2 |

ERM mistakes on the score half per seed: [17, 11, 18, 14, 10, 10, 13, 15] (of which conflicting: [9, 3, 7, 7, 6, 2, 6, 7]).

## 2. Grouping quality (stop half; true aligned/conflicting split as the answer key)

| rule | precision % | recall % | AUROC | flagged | truly conflicting |
|---|---|---|---|---|---|
| sae_knn | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.6 ± 0.0 | 0.0 ± 0.0 | 43.2 ± 2.9 |
| sae_knn_dw | 16.4 ± 6.2 | 8.0 ± 4.0 | 0.9 ± 0.0 | 20.6 ± 5.5 | 43.2 ± 2.9 |
| raw_knn | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.6 ± 0.0 | 0.0 ± 0.0 | 43.2 ± 2.9 |
| sae_gmm | 1.9 ± 0.9 | 16.7 ± 7.3 | 0.5 ± 0.0 | 387.8 ± 18.6 | 43.2 ± 2.9 |
| sae_gmm_dw | 4.0 ± 1.1 | 61.1 ± 21.5 | 0.7 ± 0.1 | 669.9 ± 111.2 | 43.2 ± 2.9 |
| raw_gmm | 1.9 ± 0.7 | 18.6 ± 5.8 | 0.5 ± 0.0 | 425.9 ± 64.1 | 43.2 ± 2.9 |
| erm_errors | 46.3 ± 10.9 | 14.1 ± 3.2 | 0.9 ± 0.0 | 13.6 ± 3.4 | 43.2 ± 2.9 |
| sae_knn_conf | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.8 ± 0.0 | 0.0 ± 0.0 | 43.2 ± 2.9 |
| oracle | 100.0 ± 0.0 | 100.0 ± 0.0 | n/a | 43.2 ± 2.9 | 43.2 ± 2.9 |

## 3. DFR on inferred groups (label-free)

| method | supervision | acc % | WGA % | conflicting acc % | ΔWGA vs ERM [95% CI] |
|---|---|---|---|---|---|
| erm | label_free | 92.0 ± 0.5 | 83.4 ± 1.4 | 84.6 ± 1.1 | – |
| dfr[sae_knn] | label_free | 91.4 ± 1.1 | 82.0 ± 3.2 | 83.8 ± 2.3 | -1.4 [-4.1, +1.4] |
| dfr[sae_knn|soft] | label_free | 91.4 ± 1.1 | 81.3 ± 3.6 | 83.9 ± 2.4 | -2.1 [-5.3, +0.9] |
| dfr[sae_knn_dw] | label_free | 91.7 ± 0.7 | 82.3 ± 2.2 | 84.8 ± 1.5 | -1.1 [-3.2, +1.0] |
| dfr[sae_knn_dw|soft] | label_free | 92.4 ± 0.6 | 84.9 ± 1.9 | 86.5 ± 1.4 | +1.5 [-0.1, +3.1] |
| dfr[raw_knn] | label_free | 91.6 ± 1.0 | 82.3 ± 2.7 | 84.1 ± 2.0 | -1.1 [-3.5, +1.4] |
| dfr[raw_knn|soft] | label_free | 91.4 ± 1.0 | 81.0 ± 2.9 | 83.6 ± 2.1 | -2.4 [-5.1, +0.1] |
| dfr[sae_gmm] | label_free | 91.2 ± 1.1 | 80.9 ± 3.3 | 83.3 ± 2.4 | -2.5 [-5.4, +0.4] |
| dfr[sae_gmm|soft] | label_free | 91.1 ± 1.0 | 80.8 ± 3.1 | 83.3 ± 2.2 | -2.6 [-5.2, +0.1] |
| dfr[sae_gmm_dw] | label_free | 91.4 ± 1.3 | 81.5 ± 4.3 | 83.8 ± 2.8 | -1.9 [-5.3, +1.6] |
| dfr[sae_gmm_dw|soft] | label_free | 91.9 ± 1.0 | 83.1 ± 3.6 | 85.0 ± 2.2 | -0.3 [-3.0, +2.4] |
| dfr[raw_gmm] | label_free | 91.3 ± 0.8 | 80.9 ± 2.5 | 83.7 ± 1.8 | -2.5 [-4.9, -0.1]* |
| dfr[raw_gmm|soft] | label_free | 91.1 ± 1.0 | 80.5 ± 2.7 | 83.2 ± 2.1 | -2.9 [-5.3, -0.4]* |
| dfr[erm_errors] | label_free | 91.2 ± 0.9 | 82.7 ± 3.0 | 83.8 ± 2.1 | -0.8 [-3.6, +1.8] |
| dfr[erm_errors|soft] | label_free | 90.9 ± 1.4 | 81.7 ± 3.7 | 83.3 ± 3.1 | -1.8 [-4.9, +1.3] |
| dfr[sae_knn_conf] | label_free | 91.5 ± 1.1 | 81.9 ± 3.2 | 84.0 ± 2.2 | -1.6 [-4.3, +1.3] |

## 4. LEACE on inferred gender (label-free)

| method | supervision | acc % | WGA % | conflicting acc % | ΔWGA vs ERM [95% CI] |
|---|---|---|---|---|---|
| erm | label_free | 92.0 ± 0.5 | 83.4 ± 1.4 | 84.6 ± 1.1 | – |
| leace[sae_knn] (skipped 8/8) | label_free | 92.0 ± 0.5 | 83.4 ± 1.4 | 84.6 ± 1.1 | +0.0 [+0.0, +0.0] |
| leace[sae_knn_dw] | label_free | 88.9 ± 1.3 | 74.9 ± 5.5 | 78.6 ± 2.4 | -8.5 [-13.3, -4.4]* |
| leace[raw_knn] (skipped 8/8) | label_free | 92.0 ± 0.5 | 83.4 ± 1.4 | 84.6 ± 1.1 | +0.0 [+0.0, +0.0] |
| leace[sae_gmm] | label_free | 91.2 ± 0.7 | 81.1 ± 2.3 | 83.2 ± 1.5 | -2.4 [-3.5, -1.1]* |
| leace[sae_gmm_dw] | label_free | 92.2 ± 0.8 | 83.5 ± 2.2 | 85.2 ± 1.7 | +0.0 [-1.6, +1.6] |
| leace[raw_gmm] | label_free | 90.8 ± 1.1 | 79.0 ± 4.0 | 82.4 ± 2.2 | -4.4 [-6.4, -2.6]* |
| leace[erm_errors] | label_free | 83.9 ± 3.6 | 66.4 ± 6.2 | 71.1 ± 5.8 | -17.0 [-20.7, -12.8]* |
| leace[sae_knn_conf] (skipped 8/8) | label_free | 92.0 ± 0.5 | 83.4 ± 1.4 | 84.6 ± 1.1 | +0.0 [+0.0, +0.0] |

## 5. References (read true groups or gender)

| method | supervision | acc % | WGA % | conflicting acc % | ΔWGA vs ERM [95% CI] |
|---|---|---|---|---|---|
| erm | label_free | 92.0 ± 0.5 | 83.4 ± 1.4 | 84.6 ± 1.1 | – |
| dfr[oracle] | group_labels | 94.4 ± 0.5 | 91.6 ± 1.6 | 92.7 ± 1.8 | +8.2 [+6.9, +9.6]* |
| leace[oracle] | gender_labels | 96.0 ± 0.5 | 93.9 ± 1.4 | 95.1 ± 1.8 | +10.5 [+9.2, +12.0]* |
| leace_gender | gender_labels | 96.1 ± 0.5 | 94.6 ± 0.7 | 95.2 ± 0.7 | +11.1 [+10.4, +12.0]* |
| leace_gender|retrain | gender_labels | 94.1 ± 0.4 | 88.8 ± 1.1 | 89.6 ± 0.8 | +5.4 [+4.2, +6.6]* |
| sae_gender_oracle | gender_labels | 96.1 ± 0.4 | 93.1 ± 0.9 | 94.1 ± 0.7 | +9.6 [+8.8, +10.3]* |
| sae_gender_oracle|retrain | gender_labels | 94.6 ± 0.5 | 89.0 ± 1.0 | 90.3 ± 1.0 | +5.6 [+4.6, +6.7]* |

## 6. Diagnostics (true groups used only to choose C, or the 2x2 cell)

| method | supervision | acc % | WGA % | conflicting acc % | ΔWGA vs ERM [95% CI] |
|---|---|---|---|---|---|
| erm | label_free | 92.0 ± 0.5 | 83.4 ± 1.4 | 84.6 ± 1.1 | – |
| dfr[sae_knn|select=true] | group_labels_selection | 92.5 ± 0.7 | 85.3 ± 1.9 | 86.5 ± 1.7 | +1.9 [-0.1, +3.8] |
| dfr[sae_knn_dw|select=true] | group_labels_selection | 91.8 ± 1.0 | 84.7 ± 1.9 | 86.3 ± 1.4 | +1.3 [-0.5, +3.1] |
| dfr[raw_knn|select=true] | group_labels_selection | 92.3 ± 1.0 | 84.4 ± 3.1 | 86.1 ± 2.4 | +1.0 [-2.0, +3.8] |
| dfr[sae_gmm|select=true] | group_labels_selection | 91.4 ± 0.8 | 83.2 ± 2.9 | 84.8 ± 2.0 | -0.2 [-2.8, +2.2] |
| dfr[sae_gmm_dw|select=true] | group_labels_selection | 92.2 ± 0.8 | 84.6 ± 2.5 | 86.2 ± 1.9 | +1.1 [-1.4, +3.6] |
| dfr[raw_gmm|select=true] | group_labels_selection | 91.5 ± 0.8 | 82.6 ± 2.8 | 84.7 ± 1.9 | -0.8 [-3.2, +1.6] |
| dfr[erm_errors|select=true] | group_labels_selection | 91.3 ± 1.5 | 83.9 ± 3.5 | 85.6 ± 3.1 | +0.5 [-2.7, +3.5] |
| dfr[sae_knn_conf|select=true] | group_labels_selection | 92.4 ± 1.1 | 84.8 ± 3.4 | 86.3 ± 2.7 | +1.4 [-1.7, +4.1] |
| dfr[oracle|select=sae_knn] | group_labels | 93.4 ± 0.7 | 87.7 ± 1.9 | 88.6 ± 1.6 | +4.3 [+2.2, +6.3]* |

## 7. Labeled SAE oracle: ablate the k most gender-separating latents (ERM probe kept)

| k | test acc % | test WGA % |
|---|---|---|
| 1 | 93.7 ± 0.5 | 82.7 ± 1.5 |
| 2 | 95.7 ± 0.9 | 91.8 ± 3.7 |
| 4 | 96.1 ± 0.3 | 93.1 ± 0.9 |
| 8 | 96.1 ± 0.3 | 93.3 ± 1.0 |
| 16 | 96.2 ± 0.4 | 93.0 ± 1.1 |
| 32 | 96.2 ± 0.4 | 93.0 ± 1.1 |
| 64 | 96.2 ± 0.3 | 93.2 ± 1.1 |

Top gender latents (seed 0; look them up on Neuronpedia, gemma-2-2b, layer 22 residual, 16k): 3497, 1208, 5195, 15496, 5789, 13888, 12460, 15231, 5077, 10043
