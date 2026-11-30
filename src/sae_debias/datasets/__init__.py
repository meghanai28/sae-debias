"""Datasets, selected with the CLI's --dataset option.

Each registered module provides:
    NAME          human-readable name for run logs
    NUM_CLASSES   number of labels
    N_ATTR        number of values of the spurious attribute; groups = N_ATTR * label + attribute,
                  and a group is "matched" when label == attribute
    load(root, seed, cal_size, train_corr, test_corr, noise_std, severity) -> (train, cal, test)
                  items are (image, label, group) tuples
    data_fingerprint(train, cal, test) -> short hash logged with every run

Phase 1: "colored_mnist" (LfF Colored MNIST).
Phase 2: "multicue_mnist" (the same LfF setup with 5 disjoint cue types; multicue_mnist.py).
"""

from sae_debias.datasets import colored_mnist, multicue_mnist

DATASETS = {
    "colored_mnist": colored_mnist,
    "multicue_mnist": multicue_mnist,
}
