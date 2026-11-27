"""Shared evaluation harness for computing overall accuracy, WGA, and collateral damage."""

import time
import numpy as np
import torch


@torch.no_grad()
def evaluate_model(
    model: torch.nn.Module,
    loader,
    device: str | torch.device,
    baseline_clean_acc: float | None = None,
) -> dict:
    """Evaluate a classification model across batches containing `(inputs, labels, groups)`.

    Args:
        model: PyTorch model to evaluate.
        loader: Iterable/DataLoader yielding `(x, y, g)` where `x` are model inputs,
            `y` are true class labels, and `g` are group IDs (used strictly for metrics).
        device: Target device (`"cuda"` or `"cpu"`).
        baseline_clean_acc: Optional overall accuracy of the unedited baseline model on
            the same evaluation set. When provided, `clean_acc_drop` measures how much
            overall accuracy dropped after the edit (positive = accuracy went down).

    Returns:
        Dictionary of summary and per-example evaluation metrics.
    """
    # Switch to eval mode so layers like Dropout and BatchNorm behave deterministically.
    model.eval()
    model = model.to(device)

    all_preds: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    all_groups: list[np.ndarray] = []

    # Measure forward-pass evaluation time so we can track inference cost cleanly.
    start_time = time.perf_counter()
    for batch in loader:
        # Unpack `(x, y, g)`; keeping group IDs here lets us compute per-group accuracy later.
        x, y, g = batch
        x = x.to(device)

        # Run forward pass without gradient tracking (`@torch.no_grad()` saves memory and time).
        logits = model(x)
        preds = logits.argmax(dim=-1).detach().cpu().numpy()

        all_preds.append(preds)
        all_labels.append(y.detach().cpu().numpy() if torch.is_tensor(y) else np.asarray(y))
        all_groups.append(g.detach().cpu().numpy() if torch.is_tensor(g) else np.asarray(g))

    infer_sec = time.perf_counter() - start_time

    # Concatenate all batch arrays into 1D vectors aligned example-by-example.
    preds_arr = np.concatenate(all_preds)
    labels_arr = np.concatenate(all_labels)
    groups_arr = np.concatenate(all_groups)

    # Boolean mask of which individual examples the model got right.
    correct_arr = preds_arr == labels_arr
    overall_acc = float(correct_arr.mean())

    # Compute accuracy separately for each group ID so we can find the hardest/worst group.
    unique_groups = np.unique(groups_arr)
    group_accs = {
        int(grp): float(correct_arr[groups_arr == grp].mean())
        for grp in unique_groups
    }

    # Worst-Group Accuracy (WGA) is the lowest accuracy across all `(label, group)` slices.
    wga = float(min(group_accs.values())) if group_accs else 0.0

    # Collateral damage: positive value means the edit hurt clean overall accuracy.
    clean_acc_drop = (
        float(baseline_clean_acc - overall_acc)
        if baseline_clean_acc is not None
        else 0.0
    )

    return {
        "overall_acc": overall_acc,
        "wga": wga,
        "group_accs": group_accs,
        "clean_acc_drop": clean_acc_drop,
        "infer_sec": float(infer_sec),
        "num_examples": int(len(labels_arr)),
        # Saving per-example correctness (0/1) enables paired bootstrap comparisons later.
        "per_example_correct": correct_arr.astype(int).tolist(),
    }