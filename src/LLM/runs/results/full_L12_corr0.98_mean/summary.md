# LLM pilot: full_L12_corr0.98_mean

Seeds: [0, 1, 2, 3, 4, 5, 6, 7]. Layer 12, train_corr 0.98, n_train 4000/class, n_cal 2000/class, grouping codes: mean-pooled. SAE: google/gemma-scope-2b-pt-res layer 12, width 16k, average L0 82; on our bios FVE 0.819, mean L0 74.9. Pool fingerprint cb8d9cb25c11.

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
| 92.1 ± 0.3 | 81.1 ± 1.3 | 99.3 ± 0.2 | 84.9 ± 0.8 | 14.4 ± 0.9 | 98.8 ± 0.3 | 81.1 ± 1.3 | 88.7 ± 0.9 | 99.7 ± 0.2 |

ERM mistakes on the score half per seed: [16, 17, 25, 15, 19, 14, 16, 10] (of which conflicting: [4, 6, 8, 3, 10, 7, 7, 5]).

## 2. Grouping quality (stop half; true aligned/conflicting split as the answer key)

| rule | precision % | recall % | AUROC | flagged | truly conflicting |
|---|---|---|---|---|---|
| sae_knn | 3.0 ± 1.2 | 19.6 ± 2.7 | 0.6 ± 0.0 | 306.4 ± 78.0 | 43.2 ± 2.9 |
| sae_knn_dw | 20.3 ± 8.5 | 27.1 ± 2.2 | 0.8 ± 0.0 | 69.5 ± 30.2 | 43.2 ± 2.9 |
| raw_knn | 0.7 ± 1.8 | 0.9 ± 2.4 | 0.6 ± 0.0 | 7.0 ± 18.1 | 43.2 ± 2.9 |
| sae_gmm | 2.2 ± 0.5 | 40.4 ± 11.2 | 0.5 ± 0.0 | 787.6 ± 140.3 | 43.2 ± 2.9 |
| sae_gmm_dw | 2.1 ± 1.2 | 36.3 ± 19.9 | 0.5 ± 0.2 | 750.0 ± 39.1 | 43.2 ± 2.9 |
| raw_gmm | 2.3 ± 0.4 | 43.5 ± 3.9 | 0.5 ± 0.0 | 828.6 ± 81.7 | 43.2 ± 2.9 |
| erm_errors | 46.3 ± 12.0 | 17.6 ± 5.2 | 0.9 ± 0.0 | 17.0 ± 5.2 | 43.2 ± 2.9 |
| sae_knn_conf | 4.8 ± 1.2 | 32.6 ± 8.6 | 0.8 ± 0.0 | 306.4 ± 78.0 | 43.2 ± 2.9 |
| oracle | 100.0 ± 0.0 | 100.0 ± 0.0 | n/a | 43.2 ± 2.9 | 43.2 ± 2.9 |

## 3. DFR on inferred groups (label-free)

| method | supervision | acc % | WGA % | conflicting acc % | ΔWGA vs ERM [95% CI] |
|---|---|---|---|---|---|
| erm | label_free | 92.1 ± 0.3 | 81.1 ± 1.3 | 84.9 ± 0.8 | – |
| dfr[sae_knn] | label_free | 90.8 ± 0.6 | 76.0 ± 1.4 | 83.0 ± 1.6 | -5.1 [-6.5, -3.8]* |
| dfr[sae_knn|soft] | label_free | 90.6 ± 0.9 | 77.3 ± 1.8 | 82.4 ± 1.8 | -3.8 [-5.5, -2.1]* |
| dfr[sae_knn_dw] | label_free | 91.7 ± 0.3 | 78.3 ± 1.6 | 86.3 ± 1.6 | -2.8 [-4.6, -1.2]* |
| dfr[sae_knn_dw|soft] | label_free | 90.7 ± 1.0 | 77.8 ± 2.1 | 83.0 ± 2.1 | -3.3 [-5.2, -1.6]* |
| dfr[raw_knn] | label_free | 91.3 ± 0.7 | 79.2 ± 2.8 | 83.9 ± 1.4 | -1.9 [-4.1, +0.1] |
| dfr[raw_knn|soft] | label_free | 90.2 ± 0.7 | 76.0 ± 1.6 | 81.7 ± 1.4 | -5.1 [-6.4, -3.8]* |
| dfr[sae_gmm] | label_free | 91.3 ± 0.6 | 79.3 ± 1.9 | 83.8 ± 1.3 | -1.8 [-3.0, -0.5]* |
| dfr[sae_gmm|soft] | label_free | 91.4 ± 0.6 | 79.4 ± 1.6 | 83.9 ± 1.4 | -1.6 [-3.0, -0.2]* |
| dfr[sae_gmm_dw] | label_free | 91.4 ± 0.7 | 80.6 ± 2.3 | 84.0 ± 1.4 | -0.4 [-2.2, +1.5] |
| dfr[sae_gmm_dw|soft] | label_free | 91.6 ± 0.8 | 81.2 ± 2.3 | 84.4 ± 1.8 | +0.1 [-1.7, +2.1] |
| dfr[raw_gmm] | label_free | 91.3 ± 0.6 | 79.3 ± 1.6 | 83.7 ± 1.1 | -1.8 [-3.2, -0.3]* |
| dfr[raw_gmm|soft] | label_free | 91.4 ± 0.7 | 79.8 ± 2.1 | 83.9 ± 1.3 | -1.2 [-2.8, +0.5] |
| dfr[erm_errors] | label_free | 90.2 ± 1.8 | 79.1 ± 2.9 | 83.1 ± 2.2 | -1.9 [-4.6, +0.5] |
| dfr[erm_errors|soft] | label_free | 89.4 ± 1.2 | 77.7 ± 1.8 | 81.9 ± 1.2 | -3.4 [-5.0, -1.9]* |
| dfr[sae_knn_conf] | label_free | 90.6 ± 0.5 | 75.1 ± 1.3 | 82.8 ± 1.0 | -5.9 [-7.4, -4.3]* |

## 4. LEACE on inferred gender (label-free)

| method | supervision | acc % | WGA % | conflicting acc % | ΔWGA vs ERM [95% CI] |
|---|---|---|---|---|---|
| erm | label_free | 92.1 ± 0.3 | 81.1 ± 1.3 | 84.9 ± 0.8 | – |
| leace[sae_knn] (skipped 8/8) | label_free | 92.1 ± 0.3 | 81.1 ± 1.3 | 84.9 ± 0.8 | +0.0 [+0.0, +0.0] |
| leace[sae_knn_dw] (skipped 8/8) | label_free | 92.1 ± 0.3 | 81.1 ± 1.3 | 84.9 ± 0.8 | +0.0 [+0.0, +0.0] |
| leace[raw_knn] (skipped 8/8) | label_free | 92.1 ± 0.3 | 81.1 ± 1.3 | 84.9 ± 0.8 | +0.0 [+0.0, +0.0] |
| leace[sae_gmm] | label_free | 91.6 ± 0.5 | 78.6 ± 1.3 | 84.0 ± 1.0 | -2.5 [-3.3, -1.8]* |
| leace[sae_gmm_dw] | label_free | 92.1 ± 0.4 | 81.1 ± 1.2 | 85.1 ± 0.9 | -0.0 [-0.3, +0.3] |
| leace[raw_gmm] | label_free | 91.5 ± 0.4 | 78.0 ± 1.7 | 83.9 ± 0.9 | -3.1 [-4.1, -2.1]* |
| leace[erm_errors] | label_free | 83.8 ± 2.6 | 63.2 ± 7.1 | 70.4 ± 5.3 | -17.8 [-23.1, -13.7]* |
| leace[sae_knn_conf] (skipped 8/8) | label_free | 92.1 ± 0.3 | 81.1 ± 1.3 | 84.9 ± 0.8 | +0.0 [+0.0, +0.0] |

## 5. References (read true groups or gender)

| method | supervision | acc % | WGA % | conflicting acc % | ΔWGA vs ERM [95% CI] |
|---|---|---|---|---|---|
| erm | label_free | 92.1 ± 0.3 | 81.1 ± 1.3 | 84.9 ± 0.8 | – |
| dfr[oracle] | group_labels | 94.1 ± 0.5 | 89.5 ± 2.7 | 91.2 ± 1.9 | +8.4 [+6.2, +10.7]* |
| leace[oracle] | gender_labels | 94.9 ± 0.3 | 90.6 ± 0.8 | 92.6 ± 0.7 | +9.5 [+8.8, +10.3]* |
| leace_gender | gender_labels | 95.4 ± 0.3 | 92.2 ± 1.1 | 93.6 ± 0.7 | +11.1 [+10.0, +12.3]* |
| leace_gender|retrain | gender_labels | 94.8 ± 0.4 | 89.1 ± 1.2 | 91.0 ± 0.8 | +8.0 [+7.2, +8.8]* |
| sae_gender_oracle | gender_labels | 94.6 ± 0.4 | 88.9 ± 1.7 | 91.1 ± 0.9 | +7.8 [+6.0, +9.8]* |
| sae_gender_oracle|retrain | gender_labels | 93.6 ± 0.3 | 85.3 ± 0.7 | 88.5 ± 0.7 | +4.2 [+3.4, +5.2]* |

## 6. Diagnostics (true groups used only to choose C, or the 2x2 cell)

| method | supervision | acc % | WGA % | conflicting acc % | ΔWGA vs ERM [95% CI] |
|---|---|---|---|---|---|
| erm | label_free | 92.1 ± 0.3 | 81.1 ± 1.3 | 84.9 ± 0.8 | – |
| dfr[sae_knn|select=true] | group_labels_selection | 91.2 ± 0.6 | 77.4 ± 2.9 | 84.7 ± 1.9 | -3.6 [-5.7, -1.4]* |
| dfr[sae_knn_dw|select=true] | group_labels_selection | 91.6 ± 0.5 | 78.7 ± 1.6 | 85.4 ± 1.5 | -2.4 [-3.6, -1.3]* |
| dfr[raw_knn|select=true] | group_labels_selection | 92.2 ± 0.8 | 82.9 ± 4.4 | 86.9 ± 2.2 | +1.9 [-1.5, +4.8] |
| dfr[sae_gmm|select=true] | group_labels_selection | 92.1 ± 0.6 | 83.7 ± 3.5 | 86.7 ± 2.2 | +2.6 [+0.2, +5.0]* |
| dfr[sae_gmm_dw|select=true] | group_labels_selection | 92.4 ± 0.9 | 86.1 ± 3.3 | 87.3 ± 2.6 | +5.1 [+2.4, +7.2]* |
| dfr[raw_gmm|select=true] | group_labels_selection | 92.0 ± 0.8 | 81.7 ± 2.6 | 85.5 ± 2.1 | +0.6 [-1.3, +2.5] |
| dfr[erm_errors|select=true] | group_labels_selection | 90.7 ± 1.3 | 80.6 ± 2.8 | 83.9 ± 1.8 | -0.5 [-2.6, +1.6] |
| dfr[sae_knn_conf|select=true] | group_labels_selection | 91.3 ± 0.7 | 77.6 ± 3.8 | 84.7 ± 2.4 | -3.5 [-6.2, -0.5]* |
| dfr[oracle|select=sae_knn] | group_labels | 93.5 ± 0.5 | 86.7 ± 1.9 | 88.9 ± 1.0 | +5.6 [+4.2, +7.1]* |

## 7. Labeled SAE oracle: ablate the k most gender-separating latents (ERM probe kept)

| k | test acc % | test WGA % |
|---|---|---|
| 1 | 93.5 ± 1.0 | 85.6 ± 2.8 |
| 2 | 94.4 ± 0.3 | 87.7 ± 0.9 |
| 4 | 94.9 ± 0.3 | 90.4 ± 0.9 |
| 8 | 94.9 ± 0.3 | 90.4 ± 0.9 |
| 16 | 94.9 ± 0.3 | 90.3 ± 0.8 |
| 32 | 94.9 ± 0.4 | 90.0 ± 1.1 |
| 64 | 94.7 ± 0.6 | 89.7 ± 1.4 |

Top gender latents (seed 0; look them up on Neuronpedia, gemma-2-2b, layer 12 residual, 16k): 11114, 2270, 11475, 2542, 7302, 563, 9682, 2164, 10388, 12613
