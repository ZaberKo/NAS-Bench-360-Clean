"""Load one dataset split for Satellite."""

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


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
    return x[selected].copy(), y[selected].copy()


class SatelliteSeries(Dataset):
    def __init__(self, x, y):
        self.x = x
        self.y = y.reshape(-1).astype(np.int64) - 1

    def __len__(self):
        return len(self.y)

    def normalized_rows(self, indices):
        return np.ascontiguousarray(normalize(self.x[indices].astype(np.float64)))

    def __getitem__(self, index):
        row = self.normalized_rows([index])[0]
        return torch.as_tensor(row, dtype=torch.float32), int(self.y[index])


def load_split(root, split):
    if split not in {"train", "val", "test"}:
        raise ValueError(f"Unknown data split: {split}")
    return SatelliteSeries(*arrays(root, split))
