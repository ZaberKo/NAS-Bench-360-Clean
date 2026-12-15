"""Load one dataset split for ECG."""

import math
import pickle
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

TRAIN_STRIDES = (500, 500 // 6, 500 // 2, 500 // 20)
EVAL_STRIDE = 25


def record_indices(count):
    # Match two sklearn train_test_split calls with random_state=0.
    first = np.random.RandomState(0).permutation(count)
    held_count = math.ceil(0.2 * count)
    held = first[:held_count]
    second = np.random.RandomState(0).permutation(held_count)
    test_count = math.ceil(0.5 * held_count)
    return {"train": first[held_count:], "val": held[second[test_count:]],
            "test": held[second[:test_count]]}


class ECGWindows(Dataset):
    def __init__(self, data, indices, *, training=False):
        label_map = {"N": 0, "A": 1, "O": 2, "~": 3}
        self.records = {}
        self.windows = []
        for record_id in indices:
            signal = np.asarray(data["data"][record_id], dtype=np.float32)
            normalized = (signal - signal.mean()) / max(float(signal.std()), 1e-12)
            label = label_map[data["label"][record_id]]
            stride = TRAIN_STRIDES[label] if training else EVAL_STRIDE
            self.records[record_id] = normalized, label
            self.windows.extend((record_id, start) for start in range(0, len(signal) - 1000, stride))

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        record, start = self.windows[index]
        signal, label = self.records[record]
        return torch.from_numpy(signal[None, start:start + 1000]), label, int(record)


def load_split(root, split):
    if split not in {"train", "val", "test"}:
        raise ValueError(f"Unknown data split: {split}")
    with (Path(root) / "challenge2017.pkl").open("rb") as source:
        data = pickle.load(source)
    ids = record_indices(len(data["data"]))
    return ECGWindows(data, ids[split], training=split == "train")
