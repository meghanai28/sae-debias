"""JTT: Just Train Twice (Liu et al., ICML 2021). REFERENCE baseline for ALL tracks (full retraining).

Matches the official code (github.com/anniesch/jtt):
  stage 1  an ERM run; the identification model is its epoch-T checkpoint (`--final_epoch T`);
           error set = training examples it misclassifies (`wrong_1_times`, process_training.py)
  stage 2  a NEW model trained from scratch on  train + Subset(train, errors * up_weight)
           (run_expt.py: ConcatDataset([train_data, upsampled_points]), so each error example
           appears 1 + up_weight times), same optimizer recipe as ERM
  select   early stopping at the epoch with the best validation worst-group accuracy
           (analysis.py: argmax of val robust_acc); (T, up_weight) chosen the same way.
           Uses group labels on the validation set only.
Grid: up_weight in {20, 50, 100} (generate_downstream.py); T in {1, 2} (the paper picks small T).
Optimizer: the same recipe as our ERM (Adam, lr 1e-3, weight decay 1e-4, batch 128, 20 epochs),
mirroring how the official code reuses the ERM recipe for stage 2.

Split discipline: both stages train on the train split only; the stop half of cal is the
validation set for early stopping and selection; the score half is unused.
"""

from __future__ import annotations

import copy
from typing import Callable, Dict, Sequence, Union

import numpy as np
import torch
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader, Subset

from sae_debias.core.interfaces import MethodResult, make_result
from sae_debias.core.protocol import set_seed

T_GRID = (1, 2)
UP_WEIGHTS = (20, 50, 100)
EPOCHS, LR, WEIGHT_DECAY, BATCH_SIZE = 20, 1e-3, 1e-4, 128


def _train_epoch(model, loader, opt, device):
    model.train()
    crit = nn.CrossEntropyLoss()
    for x, y, _ in loader:
        x, y = x.to(device), y.to(device)
        opt.zero_grad(set_to_none=True)
        crit(model(x), y).backward()
        opt.step()


@torch.no_grad()
def _predict(model, loader, device):
    model.eval()
    preds, ys, gs = [], [], []
    for x, y, g in loader:
        preds.append(model(x.to(device)).argmax(-1).cpu())
        ys.append(y.cpu()); gs.append(torch.as_tensor(g).cpu())
    return torch.cat(preds), torch.cat(ys), torch.cat(gs)


def _wga(preds, y, g) -> float:
    correct = preds == y
    return min(correct[g == k].float().mean().item() for k in g.unique())


def error_set(model_factory: Callable[[], nn.Module], train_set, *, T: int, seed: int,
              lr: float = LR, weight_decay: float = WEIGHT_DECAY, batch_size: int = BATCH_SIZE,
              device: Union[str, torch.device] = "cpu") -> np.ndarray:
    """Stage 1: train ERM for T epochs; return indices of misclassified training examples."""
    set_seed(seed)
    model = model_factory().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    for _ in range(T):
        _train_epoch(model, loader, opt, device)
    preds, y, _ = _predict(model, DataLoader(train_set, batch_size=512, shuffle=False), device)
    return torch.nonzero(preds != y).flatten().numpy()


def jtt(model_factory: Callable[[], nn.Module], train_set, stop_loader, *, t_grid: Sequence[int] = T_GRID,
        up_weights: Sequence[int] = UP_WEIGHTS, epochs: int = EPOCHS, lr: float = LR,
        weight_decay: float = WEIGHT_DECAY, batch_size: int = BATCH_SIZE, seed: int = 0,
        device: Union[str, torch.device] = "cpu") -> MethodResult:
    configs, best = [], None
    for T in t_grid:
        errors = error_set(model_factory, train_set, T=T, seed=seed, lr=lr, weight_decay=weight_decay,
                           batch_size=batch_size, device=device)
        for up in up_weights:
            data = ConcatDataset([train_set, Subset(train_set, errors.tolist() * up)])
            set_seed(seed + 1)
            model = model_factory().to(device)
            opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
            loader = DataLoader(data, batch_size=batch_size, shuffle=True)
            run_best = {"stop_wga": -1.0}
            for epoch in range(1, epochs + 1):
                _train_epoch(model, loader, opt, device)
                preds, ys, gs = _predict(model, stop_loader, device)
                wga = _wga(preds, ys, gs)
                if wga > run_best["stop_wga"]:
                    run_best = {"stop_wga": wga, "epoch": epoch, "stop_acc": (preds == ys).float().mean().item(),
                                "state": copy.deepcopy(model.state_dict())}
            cfg = {"T": T, "up_weight": up, "n_errors": int(len(errors)),
                   "error_frac": float(len(errors) / len(train_set)),
                   **{k: v for k, v in run_best.items() if k != "state"}}
            configs.append(cfg)
            if best is None or cfg["stop_wga"] > best[0]["stop_wga"]:
                best = (cfg, run_best["state"])

    cfg, state = best
    model = model_factory().to(device)
    model.load_state_dict(state)
    return make_result(
        model, 0,
        method_name="jtt",
        kind="reference",
        uses_group_labels=True,          # validation group labels for early stopping / selection only
        is_reference_row=True,
        modifies_backbone=True,
        refits_head=True,
        notes=(f"JTT (official procedure): T={cfg['T']}, up_weight={cfg['up_weight']} "
               f"({cfg['n_errors']} error examples), stage-2 epoch {cfg['epoch']}; full retraining; "
               "early stopping and (T, up_weight) chosen by stop-half worst-group accuracy"),
        extra={"selection": "group_labeled_wga", "selected": cfg, "configs": configs, "epochs": epochs},
    )
