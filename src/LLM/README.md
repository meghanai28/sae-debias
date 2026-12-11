# LLM pilot: SAE-based group inference on Gemma-2-2B

**Question.** Does SAE-based group inference (Phase 1, Section 3.4.2) work better on a language model? Our Phase 1 SAE was trained on activations from biased data, where color and digit appear together 98% of the time, so a sparse dictionary may merge them into one feature. Gemma Scope's SAEs were trained on general web text, where gender and profession are only loosely related, so they may keep gender as its own feature. This pilot tests whether that makes label-free grouping, and the DFR and LEACE edits built on it, work.

| | Phase 1 | LLM pilot |
|---|---|---|
| Input | 3×28×28 colored digit | Biography text (`hard_text`, Bias in Bios) |
| Label | Digit (10 classes) | Profession: professor vs nurse |
| Shortcut | Stroke color | Gender (male professors, female nurses) |
| Train / calibration correlation | 98% | 98% (`--train-corr`) |
| Test | Uniform colors, 100 groups | Balanced, 4 groups (434 bios each) |
| Representation | CNN hidden layer (128-d), trained on biased data | Gemma-2-2B residual stream (2304-d), frozen, mean-pooled |
| Classifier | Linear head trained with the CNN | Logistic-regression probe on frozen features |
| SAE | Our Top-k SAE, 512 latents | Gemma Scope JumpReLU, 16,384 latents |

Phase 1 results for comparison: [phase1_results.md](phase1_results.md).

## Setup

From the repo root:

```bash
uv venv .venv --python 3.12                               # any Python >= 3.10 works
uv pip install --python .venv/bin/python -e ".[llm]"
source .venv/bin/activate
python -m pytest tests/test_llm.py                        # no downloads, a few seconds
```

**Gemma access (once).** Gemma-2-2B is gated. Request access at <https://huggingface.co/google/gemma-2-2b> (approval can take a while), then run `hf auth login` with a token from your Hugging Face settings. The Gemma Scope SAEs and the dataset are not gated.

## Run

```bash
# 1. Smoke test (~1,000 bios): checks access, speed and memory. Prints tokens/s.
python -m LLM.run extract --smoke
python -m LLM.run experiment --smoke

# 2. The Gemma pass on the full pool (~17k bios, layers 12 and 22). Overnight-safe:
#    caffeinate keeps the Mac awake; rerun the same command to resume after an interruption.
caffeinate -i python -m LLM.run extract 2>&1 | tee src/LLM/runs/extract.log

# 3. Experiments on the cache (8 seeds, about 45 s per seed)
python -m LLM.run experiment --layer 22
python -m LLM.run experiment --layer 12
python -m LLM.run experiment --layer 22 --group-codes max     # grouping on max-pooled codes

# 4. Label-free latent selection (seconds per seed): do label-free scores find the gender latents?
python -m LLM.run latents --layer 22                          # writes latents.md next to summary.md

# 5. Held-out checks of the latent selection
python -m LLM.run extract --task surgeon_psychologist --layers 22   # another profession pair (~25 min)
python -m LLM.run latents --task surgeon_psychologist --layer 22
python -m LLM.run phase1-latents                              # the same scores on Phase 1 Colored MNIST
```

`--task` picks the profession pair (`data.TASKS`: `professor_nurse`, the default, and `surgeon_psychologist`). Each task gets its own cache and results folders.

The first full run downloads Gemma-2-2B (several GB). Each experiment writes `src/LLM/runs/results/<name>/summary.md`, `rows.csv` and one `seed*.json` per seed. The activation cache (`src/LLM/runs/cache/`, several GB) is not committed; results are.

## What each run reports

| Rows | Reads | What it tells us |
|---|---|---|
| `erm` | class labels | Is there a shortcut? (gap between aligned and conflicting accuracy) |
| `dfr[<rule>]`, `dfr[<rule>\|soft]` | class labels | DFR on groups inferred by each rule, hard or soft membership |
| `leace[<rule>]` | class labels | LEACE erasing the gender implied by each rule's groups |
| `dfr[oracle]`, `leace[oracle]` | true groups / gender | Same procedures with true labels on the same data: the ceiling for each rule |
| `leace_gender`, `sae_gender_oracle` (+ `\|retrain`) | gender | Strongest labeled versions, fit on more data. The SAE oracle ablates the latents that best separate genders: does the SAE have a removable gender feature at all? |
| `dfr[<rule>\|select=true]`, `dfr[oracle\|select=sae_knn]` | true groups for selection | Diagnostics: is a rule's failure in training or in choosing C? |

Grouping rules (all fit on the score half, class labels only):

| Rule | Idea |
|---|---|
| `sae_knn` | Phase 1 rule: outliers within their class in SAE code space (kNN cosine, median + 8 MAD cutoff) |
| `sae_knn_dw` | The same, with each latent weighted by how much it moves the ERM probe's decision |
| `raw_knn` | The same on raw activations: does the SAE help at all? |
| `sae_gmm`, `sae_gmm_dw`, `raw_gmm` | 2-component mixture within each class (GEORGE-style); the lighter component is "conflicting" |
| `erm_errors` | Misclassified by the ERM probe (JTT-style) |
| `sae_knn_conf` | As many as `sae_knn` flags, re-ranked by SAE score + ERM error probability |

The summary also reports each rule's precision, recall and AUROC against the true split. These are diagnostic only.

## Design choices

- **Data.** Professor (id 21) vs nurse (id 13), gender 0 = male, 1 = female. Training (4,000 per class) and calibration (2,000 per class, halved into score/stop) come from the HF train split and are disjoint in each seed. The HF dev split has too few nurses, so it is not used. Test is the HF test split, balanced to 434 bios per group (all its male nurses), and the same for every seed.
- **Representation.** Residual stream after block L (zero-indexed, what Gemma Scope's `layer_L` SAEs read), mean-pooled over tokens without BOS or padding. **Layer 22** matches SHIFT (Marks et al., 2025); layer 12 is the middle layer. Both were fixed in advance and never tuned on test labels.
- **SAE.** Gemma Scope residual, width 16k, the sparsity variant with average L0 closest to 100 (82 at layer 12, 72 at layer 22).
- **Exact edits.** Pooling is linear, so removing an SAE latent from every token and then pooling equals subtracting its pooled code times its decoder row. The labeled SAE oracle runs on the cache with no second Gemma pass.
- **Probe and DFR.** The ERM probe is L2 logistic regression (C = 1) on the standardized pooled residual. DFR uses the official L1 liblinear model and C grid, with example weights instead of resampling (same objective in expectation), and chooses C by the worst pseudo-group accuracy on the stop half.
- **LEACE without labels.** With two classes and two genders, "conflicting" fixes the gender (the opposite of the label's usual one), so each grouping gives LEACE a pseudo-gender. This does not carry back to Colored MNIST, where "conflicting" does not say which of 9 colors.
- **Cost.** A seed takes about 45 s and 7 GB of RAM at full size (measured on random data of the real shape). The Gemma pass dominates.

## Files

| File | Contents |
|---|---|
| `data.py` | Bias in Bios pool and per-seed splits |
| `gemma.py` | Gemma-2-2B loading, Gemma Scope JumpReLU SAEs, the cached extraction |
| `methods.py` | ERM probe, grouping rules, DFR, LEACE, labeled references, `run_seed` |
| `latents.py` | Label-free latent selection (scores `attribution`, `decision`, `against_label`, `random`); removes each score's top-k latents with k chosen on the stop half |
| `phase1_latents.py` | The same scores on Phase 1 Colored MNIST (Phase 1 CNN and Top-k SAE, 10-class version of the decision score) |
| `summary.py` | `summary.md` and `rows.csv` |
| `run.py` | Command line (`extract`, `experiment`, `summarize`) |
| `tests/test_llm.py` | Splits, extraction on a tiny random Gemma 2, every method on planted synthetic data |

**Not yet included:** Track 2 direction projection with label-free selection, group-contrast scoring, and the confident-mistake filter. (Track 1 on SAE latents is `latents.py`.)

## References

De-Arteaga et al. (2019), Bias in Bios. Gemma Team (2024), Gemma 2. Lieberum et al. (2024), Gemma Scope. Rajamanoharan et al. (2024), JumpReLU SAEs. Marks et al. (2025), Sparse Feature Circuits (SHIFT). Kirichenko et al. (2023), DFR. Belrose et al. (2023), LEACE. Sohoni et al. (2020), GEORGE. Liu et al. (2021), JTT.
