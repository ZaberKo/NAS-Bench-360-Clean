"""Load one dataset split for PSICOV."""

import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from protein_features import get_feature, get_map


class ProteinMaps(Dataset):
    def __init__(self, root, ids, collection, training):
        root = Path(root)
        self.ids, self.training = ids, training
        self.features = [str(root / collection / "features") + "/"]
        self.distances = [str(root / collection / "distance") + "/"]

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        pdb = self.ids[index]
        features = get_feature(pdb, self.features, 57).astype(np.float32)
        target = get_map(pdb, self.distances, len(features)).astype(np.float32)
        features = np.pad(features, ((5, 5), (5, 5), (0, 0)))
        target = np.pad(target, 5, constant_values=100)
        if self.training:
            missing = max(128 - len(features), 0)
            features = np.pad(features, ((0, missing), (0, missing), (0, 0)))
            target = np.pad(target, ((0, missing), (0, missing)), constant_values=100)
            a, b = (random.randint(0, len(features) - 128) for _ in range(2))
            features = features[a:a + 128, b:b + 128]
            target = target[a:a + 128, b:b + 128].clip(max=16)
        return torch.from_numpy(features).permute(2, 0, 1), torch.from_numpy(target)


def load_split(root, split):
    if split not in {"train", "val", "test"}:
        raise ValueError(f"Unknown data split: {split}")
    root = Path(root)
    collection = "psicov" if split == "test" else "deepcov"
    ids = [line.split()[0] for line in (root / f"{collection}.lst").read_text().splitlines()
           if line.strip()]
    if split == "train":
        ids = ids[100:]
    elif split == "val":
        ids = ids[:100]
    return ProteinMaps(root, ids, collection, split == "train")
