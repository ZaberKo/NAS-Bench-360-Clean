"""Load one dataset split for NinaPro."""

import numpy as np
import torch
from torch.utils.data import TensorDataset


def load_split(root, split):
    if split not in {"train", "val", "test"}:
        raise ValueError(f"Unknown data split: {split}")
    x = np.load(root / f"ninapro_{split}.npy", allow_pickle=False)
    y = np.load(root / f"label_{split}.npy", allow_pickle=False)
    return TensorDataset(torch.as_tensor(x, dtype=torch.float32),
                         torch.as_tensor(y, dtype=torch.long).reshape(-1))
