# Phase 1: Colored MNIST (Track 1 and Track 2)

## Setup (any machine)

Run every command from the repo root (paths such as `./data` and `./runs` are relative to it). Python 3.10+.

| machine | install |
|---|---|
| Mac (Apple Silicon, uses the MPS GPU) or any CPU-only machine | `pip install -e .` |
| NVIDIA GPU on Linux/Windows | install a CUDA build of PyTorch first, then `pip install -e .` |
| NVIDIA RTX 50-series (Blackwell, e.g. RTX 5080) | `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128` then `pip install -e .` (older CUDA builds do not support these cards) |
| Google Colab | PyTorch is preinstalled: `pip install -e .` |

Check the install and the GPU:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python -m unittest discover tests        # all tests run on CPU in a few seconds
```

Every command picks the device automatically (CUDA, then Apple MPS, then CPU); force one with `--device cuda|mps|cpu`. On CUDA, `set_seed` makes cuDNN deterministic, so `stop` and `track2` train the identical ERM model for a seed (this is verified on MPS: same per-example predictions). Every run log records the machine, PyTorch version and a fingerprint of the data split, and `summarize` warns if runs from different machines or different data are mixed.

**One experiment, one machine:** runs of `stop` and `track2` that are compared with each other should come from the same machine (they share the ERM model; different GPUs give slightly different models for the same seed). JTT trains its own models, so only its data must match (check the fingerprint in the summary).

Re-run `pip install -e .` after pulling the package reorganization; it also installs the console script `sae-debias-phase1` (was `sae-debias-track1`), which is the same as `python -m sae_debias.phase1.cli`.

## Run everything (any OS)

```bash
python -m sae_debias.phase1.cli sweep --seeds 0-7 --commands stop,track2,jtt --out-dir runs
python -m sae_debias.phase1.cli summarize --runs-dir runs
```

`sweep` runs the commands over the seeds in one Python process (no shell loop, so it works the same on Windows, macOS and Linux) and writes `runs/track1/stop_seed*.json`, `runs/track2/track2_seed*_recal.json` (Track 2 with `--recalibrate`, the default) and `runs/baselines/jtt_seed*.json`. Seeds whose output already exists are skipped, so an interrupted sweep can just be restarted (`--no-skip-existing` to redo them). Rough cost per seed: `stop` and `track2` about 5 minutes each on a laptop GPU; `jtt` about 35 minutes on a laptop GPU, much less on a desktop NVIDIA GPU.

## Summarize results

```bash
python -m sae_debias.phase1.cli summarize --runs-dir runs            # writes runs/summary.md + runs/summary_rows.csv
python -m sae_debias.phase1.cli summarize --runs-dir runs --quiet    # only write the files
```

`summarize` (code: `src/sae_debias/phase1/summarize.py`) reads every `stop_seed*.json`, `track2_seed*.json` and `jtt_seed*.json` under `--runs-dir` (any sub-folders) and writes:

- **`summary.md`**, a report with a "How to read" block and these sections:
  0. **Consistency checks**: seeds found per command, machines/PyTorch versions, data settings and data fingerprints, with warnings when runs are mixed.
  1. **Unedited ERM model**: test accuracy, WGA and the 4 group accuracies (the starting point).
  2. **Track 1**: WGA at fixed budgets k = 8/16/32/64 and the best k on test (reference only); every method x stopping rule with the k chosen, test accuracy, WGA, all 4 group accuracies and how often the rule fired; paired bootstrap 95% CIs vs. the unedited model and vs. the random control (`*` marks CIs that exclude 0). JTT appears as the all-tracks reference row.
  3. **Track 2** (one section per variant, e.g. with/without bias refit): WGA at every projection rank; every row (our methods, published baselines, references) with `family` and `supervision` tags, the rank chosen, accuracy, WGA and group accuracies; paired CIs. JTT appears here too.
- **`summary_rows.csv`**, one line per (track, method, rule, seed) with accuracy, WGA, the 4 group accuracies, device and PyTorch version: the input for plots such as WGA vs. accuracy Pareto fronts.

Groups are `2 * y + color`: g0 and g3 are color-matched, g1 and g2 color-mismatched. A worst-group gain only counts if g0/g3 do not collapse, which is why every table shows all four.

## Code layout

```
src/sae_debias/
├── __init__.py
├── cli.py                     Phase 0 smoke test (`sae-debias smoke-test`)
├── core/                      shared by every phase and track
│   ├── eval.py                accuracy, worst-group accuracy, per-example correctness
│   ├── interfaces.py          make_result(): the standard method result dict
│   ├── protocol.py            seeds (+ deterministic cuDNN), paired bootstrap CIs
│   ├── device.py              pick_device (cuda > mps > cpu, or forced) + run-environment metadata
│   └── stopping.py            cal split (score/stop halves), label-free metrics, stopping rules
├── models/
│   ├── cnn.py                 ShortcutCNN (+ hidden-neuron mask), hidden_activations()
│   ├── sae.py                 Top-k SAE (Gao et al. 2024 recipe with AuxK; `basic` = original) + health
│   └── train.py               ERM training
├── datasets/
│   └── colored_mnist.py       binary Colored MNIST + train/cal/test split + data fingerprint
├── track1/                    neuron pruning
│   ├── pruning.py             scorers (SCORERS) + fixed-budget wrappers
│   └── stopping.py            prune step by step with a stopping rule
├── track2/                    direction projection
│   ├── directions.py          direction finders (FINDERS): sae, mistake_pca, mean_diff, random
│   └── projection.py          fold projection into the classifier, rank stopping, bias refit
├── baselines/                 published methods, re-implemented to match their official code
│   ├── _head.py               shared helpers (frozen features in, linear head out)
│   ├── all_tracks/            reference baselines compared against EVERY track
│   │   └── jtt.py             JTT (Liu et al., ICML 2021): full two-stage retraining
│   └── track2/                Track 2 baselines on the frozen CNN features
│       ├── afr.py             AFR (Qiu et al., ICML 2023)
│       ├── dfr.py             DFR (Kirichenko et al., ICLR 2023), reference row
│       ├── neurontune.py      NeuronTune (Zheng et al., ICML 2025), label-free
│       └── leace.py           LEACE (Belrose et al., NeurIPS 2023), concept-labeled oracle
└── phase1/
    ├── cli.py                 `run` / `stop` (Track 1), `track2` (Track 2), `jtt` (all tracks),
    │                          `sweep` (many seeds/commands), `summarize` (report)
    └── summarize.py           builds summary.md + summary_rows.csv from the run logs
tests/                         test_stopping.py, test_track1_pruning.py, test_track2.py,
                               test_baselines.py, test_summarize.py, test_sae.py,
                               test_cli_end_to_end.py (every command on tiny fake data, CPU)
```

Run the tests with `python -m unittest discover tests`.

## Track 1: fixed budgets

Run one seed and one pruning budget:

```bash
python -m sae_debias.phase1.cli run --seed 0 --budget 16 --epochs 20 --lr 0.001
```

For multiple seeds/budgets, call the command in a shell loop:

```bash
for seed in 0 1 2 3 4 5 6 7; do
  for budget in 8 16 32 64; do
    python -m sae_debias.phase1.cli run --seed "$seed" --budget "$budget" \
      --epochs 20 --lr 0.001 --sae-latent-dim 512 --sae-k 16 --sae-epochs 30
  done
done
```

## Track 1: label-free stopping rules

```bash
python -m sae_debias.phase1.cli stop --seed 0
```

Splits the calibration set into a **score** half (ranks neurons) and a **stop** half (judges the rules), then for every method (`sae_guided`, `oneshot_gradient`, `iterative_gradient`, `magnitude`, plus a `random` ranking control; `dcwp` is currently disabled) prunes in steps of 4 up to 64 neurons under each rule:

- `fixed`: always prune to `--max-budget`.
- `loss_plateau`: stop when calibration loss stops falling (expected to stop at k=0 on in-distribution calibration data).
- `acc_drop`: stop once calibration accuracy falls more than 1 point below the unedited model.
- `balanced_acc_plateau`: stop when balanced accuracy over the unedited model's right/wrong calibration examples stops improving.

No rule reads group labels. Each result is evaluated on test at the k where the rule stopped. The log also records a test sweep over every k per method; its best k (`oracle_k`) uses test group labels and is a reference upper bound only. Output: `runs/stop_seed{seed}.json`. Use `--rules` / `--methods` (comma-separated) to run a subset.

## Track 2: direction projection

```bash
python -m sae_debias.phase1.cli track2 --seed 0                 # plain projection
python -m sae_debias.phase1.cli track2 --seed 0 --recalibrate   # + refit classifier bias after the edit
```

Instead of deleting neurons, Track 2 removes **directions** from the 128-d hidden layer. Directions come from the score half of calibration (no group labels), most important first:

- `sae`: decoder vectors of SAE features that fire more on mistakes than on correct examples.
- `mistake_pca`: top principal directions of the hidden activations on mistakes.
- `mean_diff`: mean activation on mistakes minus mean on correct examples (rank 1).
- `random`: random orthonormal directions (control).

Removing `span(D[:rank])` (orthonormalized with QR, so overlapping SAE directions are handled) is folded into the classifier weights (`W <- W A`, `b <- b + W c`), so no SAE or hook is needed at test time. The rank (0 to `--max-rank`, default 8) is chosen by each stopping rule on the stop half. `--center` replaces removed components by their calibration mean instead of 0; `--recalibrate` refits only the classifier bias after the edit using class labels (never group labels), because removing a shortcut direction can shift the decision threshold of a head trained with the shortcut present. The log includes a test sweep over every rank (`oracle_rank`, reference only). The `track2` command also runs the Track 2 baselines below. Output: `runs/track2_seed{seed}[_center][_recal].json`.

Note for the writeup: in this 2-layer CNN the edit sits on the last hidden layer, so folding it makes it a change to the classifier weights (`modifies_backbone=False` in the result metadata). In deeper models the same fold edits the next layer's weights.

## Baselines

Published baselines live in `src/sae_debias/baselines/`, split by which comparison they belong to. Each module was checked against the authors' official code (repo and file named in its docstring). Every method fits on the **score** half of calibration and selects hyperparameters/checkpoints on the **stop** half only (JTT trains on the train split and selects on the stop half), so no method gets extra tuning data. Each result row carries a `family` and a `supervision` tag.

**Track 2 baselines** (`baselines/track2/`, run by the `track2` command):

| row | method | supervision | official-code details reproduced |
|---|---|---|---|
| `afr` | AFR (AndPotap/afr) | group labels for **model selection only** | weights `exp(-gamma p_true)`, class-rebalanced, normalized; `sum w CE + lambda ||theta - theta_ERM||^2`; init at ERM head; full-batch GD, no momentum, grad-norm clip 1; early stopping + `(gamma, lambda)` by validation WGA. Grid = the paper's CelebA + Waterbirds grids; 500 epochs, lr 1e-2 |
| `afr_label_free` | AFR, our variant | label-free | identical training; `(gamma, lambda, epoch)` chosen by balanced accuracy over the ERM model's right/wrong stop-half examples |
| `neurontune` | NeuronTune (gtzheng/NeuronTune) | label-free | per-class `median(|v| mis) - median(|v| cor)` with the current masked head; union over classes of dims with score > 0; last-layer weight mask; class-balanced SGD (lr 1e-3, momentum 0.9, wd 1e-4, 200 batches of 128 per pass, 20 passes); re-identify every 2 passes; checkpoint with max SFit. README configuration (identify = tune = score half) |
| `dfr` | DFR(Val) (PolinaKirichenko/deep_feature_reweighting) | group labels (**reference row**) | sklearn L1 `LogisticRegression(liblinear)`; C grid `[1, .7, .3, .1, .07, .03, .01]` tuned on a balanced subset with WGA on held-out data; final: StandardScaler fit on training embeddings, 20 balanced refits averaged. **Change for split discipline:** final refits draw from the score half, not the whole validation set |
| `leace_oracle` | LEACE (EleutherAI/concept-erasure) | color labels (**oracle**) | the official `LeaceFitter` (shrinkage, `svd_tol=0.01`, trace constraint), fit on a group-balanced subsample of the score half (on the raw 98%-correlated data, erasing color also erases the label); folded into the classifier |

**Reference baseline for all tracks** (`baselines/all_tracks/`, its own command because it retrains the CNN):

```bash
python -m sae_debias.phase1.cli jtt --seed 0     # ~30 min per seed on a laptop GPU
```

| row | method | supervision | official-code details reproduced (anniesch/jtt) |
|---|---|---|---|
| `jtt` | JTT | group labels (**reference row**) | error set = training examples misclassified by the ERM checkpoint at epoch `T`; new model trained from scratch on `train + errors * up_weight`; early stopping and `(T, up_weight)` by validation WGA; `up_weight in {20, 50, 100}` (official grid), `T in {1, 2}`. Output: `runs/jtt_seed{seed}.json` |

All baselines for a seed use the same data, calibration split and test set as `stop` and `track2` (and the same ERM model, which is deterministic per seed), so every row is directly comparable.

## Hyperparameters used by the implementation

ERM CNN:

- Architecture: Conv2d(3,32,5,pad=2) -> ReLU -> MaxPool -> Conv2d(32,64,5,pad=2) -> ReLU -> MaxPool -> Linear(64*7*7,128) -> ReLU -> Linear(128,2)
- Optimizer: Adam
- Learning rate: `1e-3`
- Weight decay: `1e-4`
- Batch size: 128
- Epochs: 20
- Seed list: 0–7

Colored MNIST:

- Label: binary, `y = 1 if digit < 5 else 0`. Labels are clean (never flipped), so the accuracy ceiling is 100%.
- Training/calibration label-color correlation: 98% (`--train-corr`); test: 10%
- Colors: binary red/blue, assigned from the binary label
- Input difficulty: fixed Gaussian pixel noise, std 0.3 (`--noise-std`), drawn once per image and added after coloring, on all splits. It makes digit shape harder to read than color, so the ERM model leans on color.
- Dataset group ID: `2 * y + color_id`. Groups 0 and 3: color matches label; groups 1 and 2: color conflicts.
- Splits: the 60k MNIST training images are colored first, then split with a seeded permutation (`seed + 2000`) into 50k **train** (CNN training only) and 10k held-out **calibration** (`--cal-size`, default 10,000). The calibration split keeps the 98% training correlation; it is used for neuron scoring and stopping rules, never for training the CNN. Test is the 10k MNIST test set (10% correlation).
- Calibration batches include group IDs. Pruning scores use no group information.

Top-k SAE:

- Input: 128-dimensional hidden activations of the trained ERM CNN on **all** ~50k training images (`--sae-examples 0`, the default; the original setup used the first 10,240)
- Latent dimension: 512; top-k: 16; batch size 512; 30 epochs; Adam, learning rate `1e-3`, weight decay `1e-6`
- Recipe `topk_auxk` (default, `--sae-recipe topk_auxk`): the standard Top-k SAE recipe of Gao et al. (2024), with EleutherAI `sparsify` conventions where the paper leaves details open:
  - encode `z = TopK(ReLU(W_enc (x - b_pre) + b_enc))`, decode `x_hat = W_dec z + b_pre`; `b_pre` is initialized to the data mean
  - decoder columns are kept at unit norm (renormalized after every step); the encoder starts as the decoder's transpose
  - AuxK loss: a latent that has not fired during the last pass over the data is dead; the top `d_in/2 = 64` dead latents are trained to reconstruct the residual `x - x_hat`, weighted by `1/32`. This keeps the dictionary alive
- Recipe `basic` (`--sae-recipe basic --sae-examples 10240`): the original SAE, reproduced bit-for-bit (plain MSE, no `b_pre`, no decoder normalization, no AuxK). On this data it left about 88% of the 512 latents dead; it is kept as an ablation
- SAE health is logged in every run (`sae_info.health`: fraction of variance explained, alive and dead latents) and reported by `summarize`
- SAE neuron ranking: contrast mean SAE codes on mistake vs. correct calibration examples, keep only features that are MORE active on mistakes (`diff.clamp(min=0)`), and score each hidden neuron by how much those features add to it through the (signed) decoder. `signed=False` reproduces the legacy `|decoder * diff|` score for ablations.

Track 1 methods:

- SAE-guided deletion: mask the highest-scoring hidden neurons and log their IDs in score order under `extra.pruned_indices`.
- One-shot mistake-gradient: rank the signed first-order effect `sum(h * dL_mistake/dh)` over misclassified calibration examples. Zeroing neuron i changes mistake loss by about `-h_i * dL/dh_i`, so large positive scores are neurons whose removal lowers mistake loss. `signed=False` reproduces the legacy `|h * dL/dh|` score for ablations.
- Iterative mistake-gradient: recompute rankings after each 4-neuron step.
- Magnitude L2: prune lowest combined incoming and classifier-outgoing neuron L2 magnitude.
- DCWP: currently an explicit neuron-level placeholder in `pruning.py`, and **disabled in the CLI** (commented out in `phase1/cli.py`). Even oracle color-selective neuron pruning caps near the random control on this dataset, so neuron-level DCWP is skipped for now. Re-enable it once the team's canonical (weight-level) Park et al. implementation replaces the placeholder.

Budgets: 8, 16, 32, 64 hidden neurons (copy these settings for shared comparisons).

All checked-in `runs/*.json` are stale: they use the old 10-class parity dataset, trained on all 60k images, scored neurons on training mistakes, and their SAE rows predate the score-order fix. Rerun every method before comparing.

Metrics include overall accuracy, worst-group accuracy, and per-group accuracy. In this runner, `clean_acc_drop` measures the change in overall accuracy on the shifted colored test set (baseline minus edited accuracy).
