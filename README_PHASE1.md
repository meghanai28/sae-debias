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

## Hyperparameters used by the implementation

ERM CNN:

- Architecture: Conv2d(3,32,5,pad=2) -> ReLU -> MaxPool -> Conv2d(32,64,5,pad=2) -> ReLU -> MaxPool -> Linear(64*7*7,128) -> ReLU -> Linear(128,10)
- Optimizer: Adam
- Learning rate: `1e-3`
- Weight decay: `1e-4`
- Batch size: 128
- Epochs: 20
- Seed list: 0–7

Colored MNIST:

- Training label/color correlation: 95%
- Test label/color correlation: 10%
- Colors: binary red/blue, assigned from digit parity
- Dataset group ID: `2 * (digit % 2) + color_id`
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
- SAE neuron ranking: contrast mean SAE codes on mistake vs. correct calibration examples, then project feature contrast through the decoder to hidden neurons.

Track 1 methods:

- SAE-guided deletion: mask the highest-scoring hidden neurons and log their IDs in score order under `extra.pruned_indices`. The original checked-in SAE runs sorted by neuron ID before selecting the budget and need to be rerun for comparisons.
- One-shot mistake-gradient: rank `|h * dh/dL_mistake|` summed over misclassified calibration examples.
- Iterative mistake-gradient: recompute rankings after each 4-neuron step.
- Magnitude L2: prune lowest combined incoming and classifier-outgoing neuron L2 magnitude.
- DCWP: currently an explicit placeholder in `pruning.py`; replace it with the team's canonical Park et al. implementation before a final reported comparison.

Budgets: 8, 16, 32, 64 hidden neurons (copy these settings for shared comparisons).

Metrics include overall accuracy, worst-group accuracy, and per-group accuracy. In this runner, `clean_acc_drop` measures the change in overall accuracy on the shifted colored test set (baseline minus edited accuracy).
