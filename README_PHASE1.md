# Colored MNIST Track 1 quick start

## Setup

```bash
python -m pip install -e .
```

Run one seed and one pruning budget:

```bash
python -m sae_debias.cli_phase1 run --seed 0 --budget 16 --epochs 20 --lr 0.001
```

For multiple seeds/budgets, call the command in a shell loop:

```bash
for seed in 0 1 2 3 4 5 6 7; do
  for budget in 8 16 32 64; do
    python -m sae_debias.cli_phase1 run --seed "$seed" --budget "$budget" \
      --epochs 20 --lr 0.001 --sae-latent-dim 512 --sae-k 16 --sae-epochs 30
  done
done
```

## Label-free stopping rules

```bash
python -m sae_debias.cli_phase1 stop --seed 0
```

Splits the calibration set into a **score** half (ranks neurons) and a **stop** half (judges the rules), then for every method (`sae_guided`, `oneshot_gradient`, `iterative_gradient`, `dcwp`, `magnitude`, plus a `random` ranking control) prunes in steps of 4 up to 64 neurons under each rule:

- `fixed`: always prune to `--max-budget`.
- `loss_plateau`: stop when calibration loss stops falling (expected to stop at k=0 on in-distribution calibration data).
- `acc_drop`: stop once calibration accuracy falls more than 1 point below the unedited model.
- `balanced_acc_plateau`: stop when balanced accuracy over the unedited model's right/wrong calibration examples stops improving.

No rule reads group labels. Each result is evaluated on test at the k where the rule stopped. The log also records a test sweep over every k per method; its best k (`oracle_k`) uses test group labels and is a reference upper bound only. Output: `runs/stop_seed{seed}.json`. Use `--rules` / `--methods` (comma-separated) to run a subset.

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

- Input: 128-dimensional hidden activations from the trained ERM CNN
- Latent dimension: 512
- Top-k: 16
- Activation: ReLU followed by top-k sparse selection
- Loss: reconstruction MSE
- Optimizer: Adam
- Learning rate: `1e-3`
- Weight decay: `1e-6`
- Batch size: 512
- Epochs: 30
- SAE neuron ranking: contrast mean SAE codes on mistake vs. correct calibration examples, keep only features that are MORE active on mistakes (`diff.clamp(min=0)`), and score each hidden neuron by how much those features add to it through the (signed) decoder. `signed=False` reproduces the legacy `|decoder * diff|` score for ablations.

Track 1 methods:

- SAE-guided deletion: mask the highest-scoring hidden neurons and log their IDs in score order under `extra.pruned_indices`.
- One-shot mistake-gradient: rank the signed first-order effect `sum(h * dL_mistake/dh)` over misclassified calibration examples. Zeroing neuron i changes mistake loss by about `-h_i * dL/dh_i`, so large positive scores are neurons whose removal lowers mistake loss. `signed=False` reproduces the legacy `|h * dL/dh|` score for ablations.
- Iterative mistake-gradient: recompute rankings after each 4-neuron step.
- Magnitude L2: prune lowest combined incoming and classifier-outgoing neuron L2 magnitude.
- DCWP: currently an explicit placeholder in `pruning.py`; replace it with the team's canonical Park et al. implementation before a final reported comparison.

Budgets: 8, 16, 32, 64 hidden neurons (copy these settings for shared comparisons).

All checked-in `runs/*.json` are stale: they use the old 10-class parity dataset, trained on all 60k images, scored neurons on training mistakes, and their SAE rows predate the score-order fix. Rerun every method before comparing.

Metrics include overall accuracy, worst-group accuracy, and per-group accuracy. In this runner, `clean_acc_drop` measures the change in overall accuracy on the shifted colored test set (baseline minus edited accuracy).
