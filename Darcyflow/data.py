"""Load one dataset split for Darcyflow."""

from pathlib import Path

import numpy as np
import torch
from scipy.io import loadmat
from torch.utils.data import TensorDataset


def read_fields(path, indices):
    try:
        data = loadmat(path, variable_names=["coeff", "sol"])
    except NotImplementedError:
        import h5py

        with h5py.File(path, "r") as data:
            arrays = [np.asarray(data[name][::5, ::5, indices]).transpose(2, 1, 0)
                      for name in ("coeff", "sol")]
    else:
        arrays = [data[name][indices, ::5, ::5] for name in ("coeff", "sol")]
    return [torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)) for x in arrays]


def input_file(root, split):
    root = Path(root)
    if split == "test":
        return root / "piececonst_r421_N1024_smooth2.mat", slice(0, 100)
    indices = {"train": slice(0, 900), "val": slice(900, 1000)}
    if split not in indices:
        raise ValueError(f"Unknown data split: {split}")
    return root / "piececonst_r421_N1024_smooth1.mat", indices[split]


def load_split(root, split):
    coefficients, solution = read_fields(*input_file(root, split))
    return TensorDataset(coefficients.unsqueeze(-1), solution)
