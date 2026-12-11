# Phase 1 Results: Colored MNIST (8 seeds, 10-class LfF, 100 groups)

Team-reported results, recorded here as the Phase 1 reference for the LLM experiments. They were not regenerated from run logs in this repo.

---

## Track 1: Multi-Layer Unit Pruning

Across all 8 seeds under the 10-class, 100-group setup, whole-unit pruning generally damages worst-group accuracy (WGA), and SAE guidance does not outperform matched random pruning.

### Unedited ERM baseline

| Metric | Result |
|---|---|
| Overall test accuracy | 87.8 ± 2.2% |
| Worst-group accuracy (WGA) | 34.2 ± 9.5% |
| Color-matched accuracy | 99.9% |
| Color-mismatched accuracy | 86.4% |

### Fixed-budget pruning (mean WGA %)

Budgets count whole convolutional channels or hidden neurons. Because the SAE only prunes hidden neurons, Random (hidden only) is its directly matched control.

| Method | Prune 8 | Prune 16 | Prune 32 | Prune 64 |
|---|---|---|---|---|
| SAE-guided (hidden only) | 14.5 | 9.5 | 0.7 | 0.0 |
| Random (hidden only) | 29.2 | 27.4 | 13.3 | 4.4 |
| One-shot gradient (all layers) | 16.7 | 5.6 | 0.0 | 0.0 |
| Iterative gradient (all layers) | 6.5 | 1.9 | 8.6 | 2.2 |
| Magnitude (all layers) | 34.2 | 34.2 | 34.2 | 34.0 |
| Random (all layers) | 26.4 | 15.3 | 6.6 | 1.3 |

Note: a WGA of 0.0% means at least one of the 100 (digit, color) groups fails completely, not that overall accuracy is zero.

### Label-free stopping rules (mean WGA %)

Stopping rules primarily preserve WGA by halting pruning early (at or near k = 0).

| Method | Loss plateau | Accuracy drop | Balanced-accuracy plateau |
|---|---|---|---|
| SAE-guided (hidden only) | 33.3 | 3.5 | 17.9 |
| One-shot gradient (all layers) | 34.2 | 32.6 | 8.0 |
| Iterative gradient (all layers) | 34.2 | 32.9 | 9.2 |

This is a clean, defensible negative result for Track 1, not a bug. It shows that whole-unit deletion is too blunt an instrument when shortcuts and class features are entangled in a 10-class CNN, which directly motivates Track 2 (direction projection), where you erase specific shortcut subspaces instead of deleting entire neurons.

---

## Track 2 (Calibrated): Direction Projection and Baselines, With Recalibration

All eight seeds are complete on the 10-class, 100-group Colored MNIST setup with classifier bias recalibration enabled (refitting only the final bias term after direction removal). For projection methods, rank is chosen via calibration-loss stopping. Values are mean ± standard deviation across seeds.

### Main comparison (calibration-loss stopping)

| Method | Overall Accuracy | Worst-Group Accuracy (WGA) |
|---|---|---|
| Unedited ERM | 87.8 ± 2.2% | 34.2 ± 9.5% |
| SAE projection | 87.4 ± 2.1% | 31.8 ± 10.7% |
| Mistake-PCA | 87.8 ± 2.2% | 34.2 ± 9.5% |
| Mean-difference | 87.8 ± 2.2% | 33.8 ± 8.9% |
| Random projection | 87.8 ± 2.0% | 40.3 ± 10.3% |
| AFR (group labels for selection) | 87.8 ± 2.2% | 34.4 ± 9.4% |
| Label-free AFR | 87.7 ± 1.4% | 31.2 ± 15.1% |
| NeuronTune | 20.8 ± 18.2% | 0.0 ± 0.0% |
| DFR (group-supervised reference) | 88.0 ± 1.9% | 30.0 ± 17.0% |
| LEACE (concept-supervised oracle) | 93.0 ± 1.1% | 61.8 ± 9.4% |

### Fixed-rank projection sweep (mean WGA)

Removing additional directions progressively degrades both SAE and Mistake-PCA, whereas random projections remain relatively flat.

| Method | Rank 1 | Rank 2 | Rank 4 | Rank 8 |
|---|---|---|---|---|
| SAE | 30.9% | 22.9% | 19.1% | 5.5% |
| Mistake-PCA | 18.6% | 17.0% | 14.5% | 2.8% |
| Mean-difference | 34.6% | — | — | — |
| Random | 39.6% | 39.2% | 37.4% | 38.4% |

### Key findings

- **Supervised linear erasure works strongly:** LEACE improves WGA by +27.7 percentage points over unedited ERM (paired 95% CI: [23.4, 33.1]). Color-mismatched accuracy increases from 86.4% to 92.5%, while color-matched accuracy drops slightly from 99.9% to 97.3%.
- **Loss-based stopping largely prevents edits:** Mistake-PCA selects rank 0 in every seed, and SAE selects an average rank of 0.25.
- **SAE underperforms matched random projection:** Under the same stopping rule, SAE trails random projection by −8.5 WGA points (paired 95% CI: [−15.3, −2.7]).
- **Random projection's apparent gain is inconclusive:** Its +6.2 WGA point difference over ERM is not statistically significant (paired 95% CI: [−0.6, 13.9]).
- **Reweighting and neuron-tuning baselines struggle:** Neither AFR nor DFR yields a clear WGA gain under 100-group sparsity, and NeuronTune collapses (20.8% overall accuracy, 0.0% WGA).

Across eight seeds, oracle concept erasure (LEACE) substantially improved worst-group accuracy (+27.7 points), whereas mistake-driven SAE and PCA direction selection did not. Increasing projection rank caused severe WGA degradation, and conservative calibration-loss stopping largely preserved the unedited model. These results confirm that linear erasure in the penultimate representation is effective when the shortcut subspace is known, while highlighting label-free direction discovery as the primary bottleneck.

### Interpretation notes

In a 128-dimensional hidden space, a random direction is almost completely orthogonal to the few directions that actually carry digit shape. So projecting out 1 to 8 random directions barely scratches the model, which is why Random stays flat at ~38–39% WGA all the way to Rank 8.

SAE and Mistake-PCA do the exact opposite: they actively hunt for the highest-impact, highest-gradient directions on misclassified images. Because color and digit shape are entangled, they reliably lock onto load-bearing digit features and blow them up (crashing WGA to 5.5% and 2.8%).

---

## Track 2 (Plain / Base): Direction Projection and Baselines, Without Recalibration

All eight seeds are complete on the 10-class, 100-group Colored MNIST setup without classifier bias recalibration. Unedited ERM achieves 87.8 ± 2.2% overall accuracy and 34.2 ± 9.5% worst-group accuracy (WGA).

### Fixed-rank projection sweep (mean WGA)

| Method | Rank 1 | Rank 2 | Rank 4 | Rank 8 |
|---|---|---|---|---|
| SAE | 10.9% | 5.4% | 0.9% | 0.0% |
| Mistake-PCA | 7.7% | 0.0% | 0.0% | 0.0% |
| Mean-difference | 6.3% | — | — | — |
| Random | 33.9% | 33.3% | 31.3% | 31.5% |

Note: a WGA of 0.0% indicates at least one of the 100 (digit, color) groups has zero accuracy.

### Label-free stopping rules (mean WGA)

| Method | Loss plateau | Accuracy drop | Balanced-accuracy plateau |
|---|---|---|---|
| SAE | 34.2% | 15.7% | 7.9% |
| Mistake-PCA | 34.2% | 30.2% | 5.9% |
| Mean-difference | 34.2% | 19.1% | 11.8% |
| Random | 34.2% | 31.5% | 34.3% |

### Baselines (mean ± SD across 8 seeds)

| Method | Overall Accuracy | Worst-Group Accuracy (WGA) |
|---|---|---|
| AFR (group labels for selection) | 87.8 ± 2.2% | 34.4 ± 9.4% |
| Label-free AFR | 87.7 ± 1.4% | 31.2 ± 15.1% |
| NeuronTune | 20.8 ± 18.2% | 0.0 ± 0.0% |
| DFR (group-supervised reference) | 88.0 ± 1.9% | 30.0 ± 17.0% |
| LEACE (concept-supervised oracle) | 92.2 ± 1.3% | 59.8 ± 12.4% |

### Key findings

- **LEACE remains effective even without bias recalibration:** LEACE improves WGA by +25.6 percentage points over unedited ERM (paired 95% CI: [16.6, 33.4]), raising mismatched-color accuracy from 86.4% to 91.7% while matched-color accuracy shifts from 99.9% to 96.0%.
- **Plain projection severely degrades label-free methods:** Without bias recalibration, fixed-rank edits sharply reduce WGA across SAE (10.9% at rank 1; 0.0% at rank 8), Mistake-PCA (7.7% at rank 1; 0.0% by rank 2), and Mean-difference (6.3% at rank 1).
- **Loss-based stopping makes zero edits:** Calibration-loss plateau selects rank 0 for every method in every seed, preserving unedited ERM (34.2% WGA) purely by avoiding intervention.
- **Bias recalibration explains the gap between plain and calibrated runs:** Comparing rank-1 edits directly, plain projection is substantially worse than recalibrated projection for both SAE (10.9% vs. 30.9% WGA) and Mean-difference (6.3% vs. 34.6% WGA). Similarly, plain Random projection sits at ERM levels (33.9%), confirming that the apparent +6.2 WGA bump in the recalibrated run was a bias-refit effect rather than random directions removing the shortcut.

### Interpretation notes

The reason isn't that Random is actually debiasing anything (33.9% is basically identical to unedited ERM's 34.2%). It's just doing no harm:

- **Random (33.9% → 31.5%):** A random vector in 128-d space is nearly orthogonal to the model's real features, so projecting it out barely touches digit shape or class logits.
- **SAE / Mistake-PCA / Mean-diff (10.9% / 7.7% / 6.3%):** Because these methods actively hunt for high-impact directions on mistakes, without concept labels, they end up grabbing directions that are entangled with digit shape (and have big non-zero class means). Projecting those out actively breaks the classifier.

Together, three rows locate the bottleneck:

1. LEACE (59.8% WGA) proves the color shortcut is linearly erasable without recalibration.
2. Random (33.9% WGA) proves that projecting out an arbitrary direction doesn't break the model.
3. SAE / PCA (10.9% / 7.7% WGA) proves that purely automated mistake-based attribution is actively picking the wrong (shape-entangled) directions.

---

## JTT Baseline Comparison (8 seeds, 10-class LfF Colored MNIST)

JTT improves worst-group accuracy (WGA) by +16.5 percentage points over unedited ERM (paired 95% CI: [6.9, 25.6]), outperforming all mistake-driven SAE and PCA projection methods while remaining below concept-supervised LEACE (61.8% WGA). Because this implementation uses group labels for model selection, JTT is reported as a reference baseline. Values are mean ± standard deviation across 8 seeds.

| Metric | Unedited ERM | JTT (Reference Baseline) |
|---|---|---|
| Overall accuracy | 87.8 ± 2.2% | 90.2 ± 2.0% |
| Worst-group accuracy (WGA) | 34.2 ± 9.5% | 50.7 ± 10.6% |
| Color-matched accuracy | 99.9% | 99.9% |
| Color-mismatched accuracy | 86.4% | 89.1% |

**Key takeaway:** Full retraining with upweighted errors (JTT) yields a statistically significant WGA gain over ERM without sacrificing color-matched accuracy (99.9%), but still trails oracle linear concept erasure (LEACE, 61.8% WGA) and relies on group labels for model selection, reinforcing that label-free shortcut discovery is the primary bottleneck.
