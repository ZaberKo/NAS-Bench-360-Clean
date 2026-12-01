"""Load one dataset split for Spherical."""

import gzip
import pickle
from functools import lru_cache
from pathlib import Path

import torch
from torch.utils.data import Dataset


class SphericalImages(Dataset):
    def __init__(self, images, labels):
        self.images, self.labels = images, labels

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        return torch.tensor(self.images[index], dtype=torch.float32), int(self.labels[index])


@lru_cache(maxsize=1)
def read_archive(root):
    root = Path(root)
    gz_path = root / "s2_cifar100.gz"
    raw_path = root / "s2_cifar100"
    if gz_path.is_file() and gz_path.stat().st_size > 0:
        with gzip.open(gz_path, "rb") as source:
            return pickle.load(source)
    if raw_path.is_file() and raw_path.stat().st_size > 0:
        with raw_path.open("rb") as source:
            return pickle.load(source)
    raise FileNotFoundError(f"Expected s2_cifar100.gz (or s2_cifar100) under {root}.")


def load_split(root, split):
    if split not in {"train", "val", "test"}:
        raise ValueError(f"Unknown data split: {split}")
    data = read_archive(Path(root))["test" if split == "test" else "train"]
    indices = {"train": slice(0, 40_000), "val": slice(40_000, 50_000)}
    chosen = indices.get(split, slice(None))
    return SphericalImages(data["images"][chosen], data["labels"][chosen])
