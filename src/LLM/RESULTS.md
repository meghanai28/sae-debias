# Language-model results (Gemma-2-2B + Gemma Scope, Bias in Bios)

Generated from the run JSONs. 8 seeds each. Cells are change in worst-group accuracy (WGA, points) vs the unedited ERM probe, mean over seeds; `*` = paired bootstrap 95% CI excludes 0. Per-row CIs are in each run's summary.md / latents.md.

## 1. Unedited ERM probe (absolute values)

| method | supervision | prof/nurse L22 | prof/nurse L12 | surgeon/psych L22 | attorney/teacher L22 |
|---|---|---|---|---|---|
| accuracy % | – | 91.3 | 92.1 | 92.0 | 87.1 |
| WGA % | – | 80.2 | 81.1 | 83.4 | 67.0 |
| aligned acc % | – | 99.3 | 99.3 | 99.4 | 99.4 |
| conflicting acc % | – | 83.2 | 84.9 | 84.6 | 74.8 |
| gap (pts) | – | 16.1 | 14.4 | 14.8 | 24.6 |

## 2. DFR on inferred groups (label-free)

| method | supervision | prof/nurse L22 | prof/nurse L12 | surgeon/psych L22 | attorney/teacher L22 |
|---|---|---|---|---|---|
| dfr[sae_knn] | label_free | -2.2 | -5.1* | -1.4 | +1.8 |
| dfr[sae_knn|soft] | label_free | -3.9* | -3.8* | -2.1 | -1.1 |
| dfr[sae_knn_dw] | label_free | +0.1 | -2.8* | -1.1 | +5.2 |
| dfr[sae_knn_dw|soft] | label_free | -0.4 | -3.3* | +1.5 | +12.1* |
| dfr[raw_knn] | label_free | -0.6 | -1.9 | -1.1 | +1.6 |
| dfr[raw_knn|soft] | label_free | -4.9* | -5.1* | -2.4 | +0.1 |
| dfr[sae_gmm] | label_free | -1.5 | -1.8* | -2.5 | +1.3 |
| dfr[sae_gmm|soft] | label_free | -1.7 | -1.6* | -2.6 | +1.9 |
| dfr[sae_gmm_dw] | label_free | +0.0 | -0.4 | -1.9 | +9.7* |
| dfr[sae_gmm_dw|soft] | label_free | +0.4 | +0.1 | -0.3 | +12.6* |
| dfr[raw_gmm] | label_free | -1.4* | -1.8* | -2.5* | +2.0 |
| dfr[raw_gmm|soft] | label_free | -2.0* | -1.2 | -2.9* | +1.7 |
| dfr[erm_errors] | label_free | -2.3 | -1.9 | -0.8 | +0.9 |
| dfr[erm_errors|soft] | label_free | -3.8 | -3.4* | -1.8 | +1.0 |
| dfr[sae_knn_conf] | label_free | -6.9* | -5.9* | -1.6 | +2.0 |

## 3. LEACE on inferred gender (label-free)

kNN-rule rows are often the unedited probe (skipped: too few examples flagged to fit LEACE).

| method | supervision | prof/nurse L22 | prof/nurse L12 | surgeon/psych L22 | attorney/teacher L22 |
|---|---|---|---|---|---|
| leace[sae_knn] | label_free | +0.0 | +0.0 | +0.0 | +0.0 |
| leace[sae_knn_dw] | label_free | +0.0 | +0.0 | -8.5* | -4.7* |
| leace[raw_knn] | label_free | +0.0 | +0.0 | +0.0 | +0.0 |
| leace[sae_gmm] | label_free | -2.4* | -2.5* | -2.4* | -4.1* |
| leace[sae_gmm_dw] | label_free | -0.2 | -0.0 | +0.0 | +4.8* |
| leace[raw_gmm] | label_free | -1.3 | -3.1* | -4.4* | -3.3* |
| leace[erm_errors] | label_free | -16.9* | -17.8* | -17.0* | -6.3 |
| leace[sae_knn_conf] | label_free | +0.0 | +0.0 | +0.0 | +0.0 |

## 4. References (read true groups or gender)

| method | supervision | prof/nurse L22 | prof/nurse L12 | surgeon/psych L22 | attorney/teacher L22 |
|---|---|---|---|---|---|
| dfr[oracle] | group_labels | +10.6* | +8.4* | +8.2* | +22.5* |
| leace[oracle] | gender_labels | +12.8* | +9.5* | +10.5* | +22.1* |
| leace_gender | gender_labels | +13.3* | +11.1* | +11.1* | +23.7* |
| leace_gender|retrain | gender_labels | +8.2* | +8.0* | +5.4* | +10.8* |
| sae_gender_oracle | gender_labels | +11.8* | +7.8* | +9.6* | +22.0* |
| sae_gender_oracle|retrain | gender_labels | +6.0* | +4.2* | +5.6* | +9.5* |

## 5. Diagnostics (true groups used only to choose C)

| method | supervision | prof/nurse L22 | prof/nurse L12 | surgeon/psych L22 | attorney/teacher L22 |
|---|---|---|---|---|---|
| dfr[sae_knn|select=true] | group_labels_selection | -0.7 | -3.6* | +1.9 | +16.7* |
| dfr[sae_knn_dw|select=true] | group_labels_selection | -0.1 | -2.4* | +1.3 | +11.3* |
| dfr[raw_knn|select=true] | group_labels_selection | +3.0* | +1.9 | +1.0 | +16.7* |
| dfr[sae_gmm|select=true] | group_labels_selection | +1.5 | +2.6* | -0.2 | +16.9* |
| dfr[sae_gmm_dw|select=true] | group_labels_selection | +4.0* | +5.1* | +1.1 | +17.1* |
| dfr[raw_gmm|select=true] | group_labels_selection | +1.5* | +0.6 | -0.8 | +14.6* |
| dfr[erm_errors|select=true] | group_labels_selection | -1.4 | -0.5 | +0.5 | +1.0 |
| dfr[sae_knn_conf|select=true] | group_labels_selection | -6.5* | -3.5* | +1.4 | +15.5* |
| dfr[oracle|select=sae_knn] | group_labels | +8.4* | +5.6* | +4.3* | +11.6* |

## 6. Grouping quality on the stop half: precision % / recall % (true conflicting set as answer key)

| rule | prof/nurse L22 | prof/nurse L12 | surgeon/psych L22 | attorney/teacher L22 |
|---|---|---|---|---|
| sae_knn | 6 / 4 | 3 / 20 | 0 / 0 | 0 / 0 |
| sae_knn_dw | 34 / 16 | 20 / 27 | 16 / 8 | 15 / 8 |
| raw_knn | 0 / 0 | 1 / 1 | 0 / 0 | 0 / 0 |
| sae_gmm | 2 / 36 | 2 / 40 | 2 / 17 | 2 / 35 |
| sae_gmm_dw | 2 / 38 | 2 / 36 | 4 / 61 | 5 / 99 |
| raw_gmm | 2 / 40 | 2 / 43 | 2 / 19 | 2 / 43 |
| erm_errors | 51 / 21 | 46 / 18 | 46 / 14 | 44 / 26 |
| sae_knn_conf | 21 / 13 | 5 / 33 | 0 / 0 | 0 / 0 |
| oracle | 100 / 100 | 100 / 100 | 100 / 100 | 100 / 100 |

## 7. Label-free latent deletion (probe kept; k chosen on the stop half)

`decision_balanced / one_pair` is the rule preregistered for attorney/teacher (PREREGISTRATION.md); the other two tasks were development data for it. `labeled` reads gender labels.

| score | k rule | prof/nurse L22 | prof/nurse L12 | surgeon/psych L22 | attorney/teacher L22 |
|---|---|---|---|---|---|
| attribution | acc_drop | +0.1 | -2.6 | +2.6 | -2.0 |
| attribution | bal_acc | -9.0 | -5.9 | -9.0 | -9.4 |
| decision | acc_drop | +11.4* | +3.7* | +3.0 | -0.2 |
| decision | bal_acc | +8.8* | +1.0 | +2.6 | +15.1* |
| against_label | acc_drop | +8.7* | +3.7* | +2.2 | +11.5* |
| against_label | bal_acc | +7.2* | +2.5* | +3.7* | +17.4* |
| random | acc_drop | +0.1 | +0.3 | -0.2* | -0.2* |
| random | bal_acc | +0.0 | +0.0 | +0.0 | -0.1 |
| random | one_pair | +0.0 | – | +0.0 | -0.0* |
| decision_balanced | acc_drop | +11.1* | – | +6.5* | +0.0 |
| decision_balanced | bal_acc | +10.1* | – | +2.5 | +17.1* |
| decision_balanced | one_pair | +12.0* | – | +7.8* | +8.9* |
| labeled | true_stop_wga | +11.8* | +7.1* | +9.6* | +22.0* |

Rank of the she/her latent (3497) under the label-free `decision` score, per seed: prof/nurse L22: [1, 1, 1, 1, 1, 1, 1, 1]; prof/nurse L12: ['n/a', 'n/a', 'n/a', 'n/a', 'n/a', 'n/a', 'n/a', 'n/a']; surgeon/psych L22: [1, 2, 1, 1, 1, 1, 1, 1]; attorney/teacher L22: [1, 1, 1, 1, 1, 1, 1, 1]

## 8. Same latent deletion on Phase 1 Colored MNIST (CNN + our Top-k SAE)

Unedited CNN WGA 28.8% (this Mac). Cells: change in WGA vs unedited.

| score | k rule | change |
|---|---|---|
| attribution | acc_drop | +7.0 |
| attribution | bal_acc | -2.9 |
| decision | acc_drop | -23.8* |
| decision | bal_acc | -12.7* |
| against_label | acc_drop | -20.6* |
| against_label | bal_acc | -23.5* |
| random | acc_drop | -16.2* |
| random | bal_acc | -11.2* |
| labeled | true_stop_balanced | +3.7 |
