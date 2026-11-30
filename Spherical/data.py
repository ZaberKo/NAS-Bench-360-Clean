"""Load one dataset split for Spherical."""

import gzip
import pickle
from functools import lru_cache

import torch
from torch.utils.data import Dataset


class SphericalImages(Dataset):
    def __init__(self, images, labels):
        self.images, self.labels = images, labels

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        return torch.as_tensor(self.images[index], dtype=torch.float32), int(self.labels[index])


@lru_cache(maxsize=1)
def read_archive(root):
    path = root / "s2_cifar100.gz"
    source = gzip.open(path, "rb") if path.is_file() else (root / "s2_cifar100").open("rb")
    with source:
        return pickle.load(source)


def load_split(root, split):
    if split not in {"train", "val", "test"}:
        raise ValueError(f"Unknown data split: {split}")
    data = read_archive(root)["test" if split == "test" else "train"]
    indices = {"train": slice(0, 40_000), "val": slice(40_000, 50_000)}
    chosen = indices.get(split, slice(None))
    return SphericalImages(data["images"][chosen], data["labels"][chosen])
