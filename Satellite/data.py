"""Load one dataset split for Satellite."""

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import TensorDataset


HOLDOUT_SIZE = 100_000


def normalize(x):
    return (x - x.mean(axis=1, keepdims=True)) / x.std(axis=1, keepdims=True).clip(min=1e-12)


def arrays(root, split):
    root = Path(root)
    source = "test" if split == "test" else "train"
    values = np.load(root / f"satellite_{source}.npy", allow_pickle=True).item()
    x, y = values["data"], values["label"]
    if source == "train" and len(x) <= HOLDOUT_SIZE:
        raise ValueError("The official satellite_train.npy must have more than 100,000 samples.")
    if source == "test" and len(x) != HOLDOUT_SIZE:
        raise ValueError("Expected 100,000 samples in the official satellite_test.npy.")
    indices = {"train": slice(None, -HOLDOUT_SIZE), "val": slice(-HOLDOUT_SIZE, None)}
    selected = indices.get(split, slice(None))
    x_norm = np.ascontiguousarray(normalize(x[selected].astype(np.float64)), dtype=np.float32)
    labels = np.ascontiguousarray(y[selected].reshape(-1).astype(np.int64) - 1)
    return x_norm, labels


def load_split(root, split):
    if split not in {"train", "val", "test"}:
        raise ValueError(f"Unknown data split: {split}")
    x, y = arrays(root, split)
    return TensorDataset(torch.from_numpy(x), torch.from_numpy(y))
