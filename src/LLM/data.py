"""Bias in Bios: professor vs nurse, with gender as the shortcut (the SHIFT task, Marks et al. 2025).

Source: Hugging Face `LabHC/bias_in_bios` (De-Arteaga et al., 2019). Columns: hard_text,
profession (21 = professor, 13 = nurse), gender (0 = male, 1 = female).

Encoding used everywhere in this package:
    y  label      0 = professor, 1 = nurse
    a  attribute  0 = male, 1 = female   (the shortcut; read only by oracle rows and diagnostics)
    g  group      2 * y + a: 0 male professor, 1 female professor, 2 male nurse, 3 female nurse
    aligned when a == y (male professor, female nurse), conflicting otherwise.

The POOL is the fixed set of bios run through Gemma once (gemma.py):
    - from the HF train split: `pool_aligned` bios from each aligned cell and `pool_conflicting`
      from each conflicting cell (all of them if the cell is smaller);
    - from the HF test split: a balanced test set, every cell as large as the smallest one
      (male nurses: 434), capped at `test_per_cell`.
Each seed then draws, from the train-split pool, an ERM training set and a DISJOINT calibration
set, both at `train_corr`. This is the Phase 1 setup: calibration keeps the training correlation
and is used only to choose edits, never to train the ERM probe. Calibration is halved into a
score half (fit) and a stop half (select), stratified by class only. The test set is the same
for every seed.

The HF dev split is not used: it has too few nurses (1,722 female, 174 male) for a calibration
set of 2,000 per class.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Dict, List

import numpy as np

HF_DATASET = "LabHC/bias_in_bios"
# Tasks: (class-0 profession id, class-1 profession id, class names). Class 0 is aligned with male,
# class 1 with female. HF profession ids are alphabetical (13 nurse, 21 professor, 22 psychologist,
# 25 surgeon). professor_nurse is the SHIFT task; surgeon_psychologist is the held-out check.
TASKS = {
    "professor_nurse": (21, 13, ("professor", "nurse")),
    "surgeon_psychologist": (25, 22, ("surgeon", "psychologist")),
    "attorney_teacher": (2, 26, ("attorney", "teacher")),
}
DEFAULT_TASK = "professor_nurse"
PROFESSOR, NURSE = 21, 13
CLASS_NAMES = ("professor", "nurse")
POOL_SEED = 1234          # fixes which bios enter the pool; independent of experiment seeds


def group_names(task: str = DEFAULT_TASK):
    c0, c1 = TASKS[task][2]
    return (f"male {c0}", f"female {c0}", f"male {c1}", f"female {c1}")


GROUP_NAMES = group_names()


def group_id(y, a) -> np.ndarray:
    return 2 * np.asarray(y) + np.asarray(a)


def is_conflicting(y, a) -> np.ndarray:
    return np.asarray(y) != np.asarray(a)


@dataclass
class Pool:
    texts: List[str]
    y: np.ndarray            # label
    a: np.ndarray            # gender (shortcut attribute)
    part: np.ndarray         # 0 = train-split pool, 1 = test set
    hf_row: np.ndarray       # row in the HF split it came from (provenance)
    task: str = DEFAULT_TASK

    @property
    def g(self) -> np.ndarray:
        return group_id(self.y, self.a)

    def __len__(self) -> int:
        return len(self.y)

    def fingerprint(self) -> str:
        h = hashlib.sha1()
        for arr in (self.y, self.a, self.part, self.hf_row):
            h.update(np.ascontiguousarray(arr, dtype=np.int64).tobytes())
        return h.hexdigest()[:12]

    def counts(self) -> Dict[str, Dict[str, int]]:
        out = {}
        names = group_names(self.task)
        for part, name in ((0, "train_pool"), (1, "test")):
            m = self.part == part
            out[name] = {names[k]: int((m & (self.g == k)).sum()) for k in range(4)}
        return out


def build_pool(pool_aligned: int = 7000, pool_conflicting: int = 600, test_per_cell: int = 1000,
               dataset=None, task: str = DEFAULT_TASK) -> Pool:
    """Pick the bios to embed. `dataset`: a datasets.DatasetDict (defaults to the HF download)."""
    if dataset is None:
        from datasets import load_dataset
        dataset = load_dataset(HF_DATASET)
    pid0, pid1, _ = TASKS[task]
    rng = np.random.RandomState(POOL_SEED)
    texts: List[str] = []
    ys, attrs, parts, rows = [], [], [], []
    for part, split in ((0, "train"), (1, "test")):
        ds = dataset[split]
        prof = np.asarray(ds["profession"])
        gen = np.asarray(ds["gender"])
        cells = {(y, a): np.where((prof == pid) & (gen == a))[0]
                 for y, pid in ((0, pid0), (1, pid1)) for a in (0, 1)}
        if part == 0:
            sizes = {cell: (pool_aligned if cell[0] == cell[1] else pool_conflicting) for cell in cells}
        else:
            n = min(test_per_cell, min(len(v) for v in cells.values()))
            sizes = {cell: n for cell in cells}
        for (y, a), idx in cells.items():
            take = np.sort(rng.permutation(idx)[: sizes[(y, a)]])
            texts += list(ds.select(take.tolist())["hard_text"])
            ys.append(np.full(len(take), y))
            attrs.append(np.full(len(take), a))
            parts.append(np.full(len(take), part))
            rows.append(take)
    cat = lambda xs: np.concatenate(xs).astype(np.int64)
    return Pool(texts=texts, y=cat(ys), a=cat(attrs), part=cat(parts), hf_row=cat(rows), task=task)


@dataclass
class Splits:
    train: np.ndarray        # indices into the pool
    score: np.ndarray
    stop: np.ndarray
    test: np.ndarray


def seed_splits(pool: Pool, seed: int, n_train: int = 4000, n_cal: int = 2000,
                train_corr: float = 0.98) -> Splits:
    """ERM training set and a disjoint calibration set (n per class, `train_corr` aligned),
    calibration halved into score / stop (stratified by class), and the fixed test set."""
    rng = np.random.RandomState(seed)
    train, cal = [], []
    n_al_tr = int(round(n_train * train_corr))
    n_al_cal = int(round(n_cal * train_corr))
    for y in (0, 1):
        for a, n_tr, n_c in ((y, n_al_tr, n_al_cal), (1 - y, n_train - n_al_tr, n_cal - n_al_cal)):
            idx = np.where((pool.part == 0) & (pool.y == y) & (pool.a == a))[0]
            if len(idx) < n_tr + n_c:
                raise ValueError(f"pool has {len(idx)} {group_names(pool.task)[2 * y + a]} bios, need {n_tr + n_c}: "
                                 "lower --n-train/--n-cal or rebuild the pool with more bios")
            perm = rng.permutation(idx)
            train.append(perm[:n_tr])
            cal.append(perm[n_tr:n_tr + n_c])
    cal_all = np.concatenate(cal)
    score, stop = [], []
    for y in (0, 1):
        c = rng.permutation(cal_all[pool.y[cal_all] == y])
        score.append(c[: len(c) // 2])
        stop.append(c[len(c) // 2:])
    return Splits(train=np.sort(np.concatenate(train)), score=np.sort(np.concatenate(score)),
                  stop=np.sort(np.concatenate(stop)), test=np.where(pool.part == 1)[0])
