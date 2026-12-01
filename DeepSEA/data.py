"""Load one dataset split for DeepSEA."""

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class SequenceDataset(Dataset):
    def __init__(self, x, y):
        self.x, self.y = x, y

    def __len__(self):
        return len(self.x)

    def __getitem__(self, index):
        return (torch.as_tensor(self.x[index].T, dtype=torch.float32),
                torch.as_tensor(self.y[index], dtype=torch.float32))


def load_split(root, split):
    if split not in {"train", "val", "test"}:
        raise ValueError(f"Unknown data split: {split}")
    with np.load(Path(root) / "deepsea_filtered.npz", allow_pickle=False) as data:
        return SequenceDataset(data[f"x_{split}"], data[f"y_{split}"])
