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
  1. **Unedited ERM model and SAE health**: test accuracy, WGA, matched / mismatched accuracy (the starting point); live and dead SAE latents and fraction of variance explained.
  2. **Track 1**: WGA at fixed budgets k = 8/16/32/64 and the best k on test (reference only); where the global ranking prunes from (units per layer at each k); every method x stopping rule with the k chosen, units per layer, test accuracy, WGA, matched / mismatched accuracy and how often the rule fired; paired bootstrap 95% CIs vs. the unedited model and vs. random pruning over the same units (`*` marks CIs that exclude 0). JTT appears as the all-tracks reference row.
  3. **Track 2** (one section per variant, e.g. with/without bias refit): WGA at every projection rank; every row (our methods, published baselines, references) with `family` and `supervision` tags, the rank chosen, accuracy, WGA, matched / mismatched accuracy; paired CIs. JTT appears here too.
- **`summary_rows.csv`**, one line per (track, method, rule, seed) with accuracy, WGA, matched / mismatched accuracy, device and PyTorch version: the input for plots such as WGA vs. accuracy Pareto fronts.

Groups are the 100 (digit, color) cells. A cell is *matched* when the color is the digit's own color. Overall test accuracy is LfF's "unbiased accuracy" (test colors are uniform) and mismatched accuracy is LfF's "bias-conflicting accuracy". A worst-group gain only counts if matched accuracy does not collapse, which is why every table shows both.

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
│   ├── cnn.py                 ShortcutCNN with prunable units (conv1/conv2 channels, hidden neurons)
│   ├── sae.py                 Top-k SAE (Gao et al. 2024 recipe with AuxK; `basic` = original) + health
│   └── train.py               ERM training
├── datasets/                  registry for --dataset (Phase 2 adds its dataset here)
│   └── colored_mnist.py       LfF Colored MNIST (official generator) + train/cal/test split + fingerprint
├── track1/                    unit pruning (conv channels + hidden neurons)
│   ├── pruning.py             scorers (SCORERS) + fixed-budget hidden-neuron wrappers (`run`)
│   ├── units.py               global unit index across layers, masks, per-layer counts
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
                               test_baselines.py, test_summarize.py, test_sae.py, test_units.py,
                               test_colored_mnist.py,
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

Splits the calibration set into a **score** half (ranks units) and a **stop** half (judges the rules), then for every method (`sae_guided`, `oneshot_gradient`, `iterative_gradient`, `magnitude`, plus a `random` ranking control; `dcwp` is currently disabled) prunes in steps of 4 up to 64 units under each rule.

**Units and layers.** Units are conv1 channels (32), conv2 channels (64) and hidden neurons (128), pruned whole (a channel's entire activation map, or a neuron). By default (`--prune-layers conv1,conv2,hidden`) the main rows rank units from all three layers in **one global list**, as attribution-based pruning does (Taylor criterion, Molchanov et al. 2017/2019; Sparse Feature Circuits): mistake-gradient scores are first-order estimates of the change in mistake loss, so they are comparable across layers. SAE guidance only scores hidden neurons (the SAE lives there); magnitude norms are divided by each layer's mean. With `--layer-controls` (default) the same one-shot gradient is also run **inside each single layer** (`oneshot_gradient@conv1/@conv2/@hidden`), each with a random control over the same units (`random@conv1/...`), to show where the shortcut lives and whether pooling layers helps. Every result logs how many units it pruned from each layer. `--prune-layers hidden` reproduces the original hidden-only Track 1.

Stopping rules:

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

- `sae`: decoder vectors of the SAE features whose removal most lowers the loss on calibration mistakes (attribution, see Top-k SAE below; `--sae-rule contrast` is the earlier "fires more on mistakes" rule, kept as an ablation).
- `mistake_pca`: top principal directions of the hidden activations on mistakes.
- `mean_diff`: mean activation on mistakes minus mean on correct examples (rank 1).
- `random`: random orthonormal directions (control).

Removing `span(D[:rank])` (orthonormalized with QR, so overlapping SAE directions are handled) is folded into the classifier weights (`W <- W A`, `b <- b + W c`), so no SAE or hook is needed at test time. The rank (0 to `--max-rank`, default 8) is chosen by each stopping rule on the stop half. `--center` replaces removed components by their calibration mean instead of 0; `--recalibrate` refits only the classifier bias after the edit using class labels (never group labels), because removing a shortcut direction can shift the decision threshold of a head trained with the shortcut present. The log includes a test sweep over every rank (`oracle_rank`, reference only). The `track2` command also runs the Track 2 baselines below. Output: `runs/track2_seed{seed}[_center][_recal].json`.

Note for the writeup: in this 2-layer CNN the edit sits on the last hidden layer, so folding it makes it a change to the classifier weights (`modifies_backbone=False` in the result metadata). In deeper models the same fold edits the next layer's weights.

## Track 2: DFR on inferred groups (label-free head retraining)

Instructor feedback: most methods that remove spurious correlations first split the data into
bias-aligned vs bias-conflicting examples, so we may use such a split too, as long as it is
inferred without group labels. `dfr_inferred` does that and then runs the DFR procedure on the split:

- `core/groups.py` (shared, reusable by any track or phase): an example is **conflicting** when it
  is an outlier within its class in SAE code space (1 - mean cosine to its 10 nearest same-class
  score-half codes, above median + `--group-mad-k` MADs, default 8). Pseudo-group =
  `2 * label + conflicting` (20 groups, not the 100 sparse color cells). The first version
  (`dfr_inferred_vote`: harmful SAE features vote for their owner class) is kept as an ablation;
  it ranks features from calibration mistakes, and the ERM model makes only ~15 of those.
- `track2/dfr_inferred.py`: DFR(Val) with those pseudo-groups in place of group labels. C is
  chosen by worst pseudo-group accuracy on the stop half. `--group-balance upsample` (default) gives
  every pseudo-group equal weight by drawing with replacement; `subsample` is the official DFR rule.

Rows added to `track2`: `dfr_inferred` (SAE kNN groups, label-free), `dfr_inferred_vote` (ablation),
`dfr_inferred_errors` (ablation:
groups = ERM right/wrong) and `dfr_oracle_coarse` (reference: the TRUE aligned/conflicting split,
same 20 groups). Each run logs pseudo-group precision/recall against the true split under
`grouping_quality` (diagnostic only), and `summarize` adds a pseudo-group quality table.

First results (seed 0, CPU, test acc / WGA %): unedited 89.0 / 30.0; `dfr_oracle_coarse` 88.5 / 33.7;
`dfr_inferred` 83.5 / 8.9 (mad_k 8: pseudo-groups P 0.59, R 0.80) and 86.1 / 22.8 (mad_k 12: P 0.75,
R 0.74); official 100-group `dfr` 86.5 / 9.3. The SAE grouping finds conflicting images well
(AUROC 0.976 vs 0.962 on the raw hidden layer), but last-layer retraining has little headroom on this
model even with perfect groups. Needs all seeds before drawing conclusions.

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

- Architecture: Conv2d(3,32,5,pad=2) -> ReLU -> MaxPool -> Conv2d(32,64,5,pad=2) -> ReLU -> MaxPool -> Linear(64*7*7,128) -> ReLU -> Linear(128,10)
- Optimizer: Adam
- Learning rate: `1e-3`
- Weight decay: `1e-4`
- Batch size: 128
- Epochs: 20
- Seed list: 0–7

Dataset (`--dataset colored_mnist`, the only one in Phase 1; Phase 2 registers its own in `src/sae_debias/datasets/__init__.py`):

- **LfF Colored MNIST** (Learning from Failure, Nam et al. 2020; also DCWP's benchmark), generated exactly as LfF's official code (`make_dataset.py`, `colored_mnist_protocol.py`): label = digit (10 classes); each digit has a color from LfF's official palette; the digit strokes are colored with `clamp(color + N(0, std^2))`, background black, quantized to uint8.
- Bias-aligned fraction: 98% of training/calibration images have their digit's own color (`--train-corr 0.98` = LfF skew 2%; LfF's grid is 5%, 2%, 1%, 0.5%); the other 2% get the other 9 colors in equal shares, assigned deterministically as LfF does. Test: every color equally often per digit (LfF's unbiased split).
- Color jitter: `--color-severity` 1..5 = std 0.05, 0.02, 0.01, 0.005, 0.002 (default 4, as in LfF's README). No pixel noise (`--noise-std 0`, as in LfF).
- Groups (diagnostic only): `10 * digit + color`, the 100 (digit, color) cells; matched = digit's own color. In a 5k stop half with 2% conflicting images most mismatched cells hold only 0-2 images, so group-labeled model selection (official AFR, DFR, JTT) is noisy; label-free methods are unaffected.
- Splits: the 60k MNIST training images are colored first, then split with a seeded permutation (`seed + 2000`) into 50k **train** (CNN training only) and 10k held-out **calibration** (`--cal-size`). Calibration keeps the 98% correlation and is used only to choose edits and stop, never to train the CNN. Test is the 10k MNIST test set.

Top-k SAE:

- Input: 128-dimensional hidden activations of the trained ERM CNN on **all** ~50k training images (`--sae-examples 0`, the default; the original setup used the first 10,240)
- Latent dimension: 512; top-k: 16; batch size 512; 30 epochs; Adam, learning rate `1e-3`, weight decay `1e-6`
- Recipe `topk_auxk` (default, `--sae-recipe topk_auxk`): the standard Top-k SAE recipe of Gao et al. (2024), with EleutherAI `sparsify` conventions where the paper leaves details open:
  - encode `z = TopK(ReLU(W_enc (x - b_pre) + b_enc))`, decode `x_hat = W_dec z + b_pre`; `b_pre` is initialized to the data mean
  - decoder columns are kept at unit norm (renormalized after every step); the encoder starts as the decoder's transpose
  - AuxK loss: a latent that has not fired during the last pass over the data is dead; the top `d_in/2 = 64` dead latents are trained to reconstruct the residual `x - x_hat`, weighted by `1/32`. This keeps the dictionary alive
- Recipe `basic` (`--sae-recipe basic --sae-examples 10240`): the original SAE, reproduced bit-for-bit (plain MSE, no `b_pre`, no decoder normalization, no AuxK). On this data it left about 88% of the 512 latents dead; it is kept as an ablation
- SAE health is logged in every run (`sae_info.health`: fraction of variance explained, alive and dead latents) and reported by `summarize`
- SAE feature selection (`--sae-rule attribution`, default): attribution patching on SAE features (Marks et al. 2024, Sparse Feature Circuits). With `h = W_dec z + b_pre + error`, the score of feature f is `sum over calibration mistakes of z_f * (dL/dh . d_f)`, the first-order drop in mistake loss from zeroing it; positive = harmful. Track 2 removes the decoder directions of the top harmful features; Track 1 scores each hidden neuron by how much of the harmful features' attribution flows through it. `--sae-rule contrast` is the earlier rule (mean code on mistakes minus correct), kept as an ablation.

Track 1 methods:

- SAE-guided deletion: mask the highest-scoring hidden neurons (SAE attribution routed to neurons) and log them in score order under `extra.pruned_indices`.
- One-shot mistake-gradient: rank units by the signed first-order effect `sum(a * dL_mistake/da)` over misclassified calibration examples (summed over a channel's map for conv units). Zeroing a unit changes mistake loss by about `-sum(a * dL/da)`, so large positive scores are units whose removal lowers mistake loss. `signed=False` reproduces the legacy absolute score for ablations.
- Iterative mistake-gradient: recompute rankings after each 4-unit step.
- Magnitude L2: prune units with the lowest incoming + outgoing weight norm (normalized per layer when several layers compete).
- DCWP: currently an explicit neuron-level placeholder in `pruning.py`, and **disabled in the CLI** (commented out in `phase1/cli.py`). Even oracle color-selective neuron pruning caps near the random control on this dataset, so neuron-level DCWP is skipped for now. Re-enable it once the team's canonical (weight-level) Park et al. implementation replaces the placeholder.

Budgets: 8, 16, 32, 64 units (copy these settings for shared comparisons).

Earlier run logs (the binary red/blue dataset, the parity dataset) were removed; rerun everything with the current code.

Metrics include overall accuracy, worst-group accuracy, and per-group accuracy. In this runner, `clean_acc_drop` measures the change in overall accuracy on the shifted colored test set (baseline minus edited accuracy).
