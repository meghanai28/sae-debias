# Preregistration: label-free latent removal on a third task

Written 2026-12-11 and committed **before** any attorney/teacher activations were extracted or any result on that task was seen. The commit that adds this file is the timestamp.

## What we knew when writing this (development data)

- **professor vs nurse** (layer 22, 8 seeds): the decision score, defined after the labeled SAE oracle had shown that two latents carry the gender shortcut, gave +11.4 WGA [95% CI +10.2, +12.5] with the accuracy-drop stopping rule.
- **surgeon vs psychologist** (first held-out task): the same rule gave +3.0 [−1.4, +7.0], not significant. In most seeds the he/his latent ranked 3rd, so k = 1–2 removed only the she/her latent and left the probe lopsided.
- **Phase 1 Colored MNIST**: the decision score failed (−23.8), and even a color-labeled latent ranking did not help (+3.7, n.s.).
- From these two text tasks we developed **balanced pair removal**: split latents by the direction they push the probe and remove the top latent on each side. Rule `one_pair` (exactly one pair, k = 2) gave +12.0 [+11.1, +12.9] and +7.8 [+5.5, +9.9]. We chose it over `acc_drop` and `bal_acc` because it did best on both development tasks and needs no stopping rule.

Both text tasks are therefore development data for this rule. The test below is the only confirmatory evidence for it.

## Hypothesis

On a new Bias in Bios profession pair, removing the top balanced pair of SAE latents ranked by the decision score raises worst-group accuracy over the unedited probe, without reading gender or group labels.

## Primary analysis (the only one that decides success)

| Item | Fixed setting |
|---|---|
| Task | **attorney** (class 0, male-aligned, profession id 2) vs **teacher** (class 1, female-aligned, id 26), Bias in Bios (`LabHC/bias_in_bios`), task name `attorney_teacher` |
| Data | `build_pool` defaults (female teachers cap at the 6,343 available); `seed_splits` with n_train 4,000 and n_cal 2,000 per class, train_corr 0.98; balanced test set (capped at 1,000 per group); seeds 0–7 |
| Features | Gemma-2-2B, residual stream after block 22, mean-pooled (BOS and padding excluded), max 256 tokens, bfloat16 |
| SAE | Gemma Scope `layer_22/width_16k/average_l0_72` |
| ERM probe | L2 logistic regression, C = 1, standardized pooled residual, fit on the training set |
| Method | `latents.py`, score `decision_balanced`, rule `one_pair`: decision score on the score half, latents split by the sign of W_dec[j] · w, remove the top latent of each sign (k = 2), probe unchanged |
| Outcome | Test WGA over the 4 (profession, gender) groups |
| Statistics | `paired_bootstrap_ci` (sae_debias.core.protocol; 10,000 resamples, seed 42) over the 8 seeds |

**Success requires both:**

1. ΔWGA vs the unedited probe has a 95% CI with lower bound > 0.
2. ΔWGA vs the random-pair control (`random`, rule `one_pair`: 2 random active latents) has a 95% CI with lower bound > 0.

Anything else is reported as a failure.

## Secondary (reported, not used to decide success)

The original rule (`decision`, `acc_drop`); `decision_balanced` with `acc_drop` and `bal_acc`; the labeled SAE oracle; the ranks of the labeled gender latents; and the full `experiment` run (DFR, LEACE and the labeled references).

## Known limitation

All three tasks use gender in Bias in Bios at layer 22. The same pronoun latents (3497 she/her, 1208 he/his on Neuronpedia) will probably carry the shortcut again. So this tests the rule on a new profession pair and a new probe, not on a different kind of shortcut.

## Commands

```bash
python -m LLM.run extract --task attorney_teacher --layers 22
python -m LLM.run latents --task attorney_teacher --layer 22
python -m LLM.run experiment --task attorney_teacher --layer 22
```
