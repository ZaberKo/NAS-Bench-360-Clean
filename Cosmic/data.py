"""Load one dataset split for Cosmic."""

from os.path import abspath
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from fields import field_type


def paths_for(root, split):
    root = Path(abspath(root))
    source = "test" if split == "test" else "train"
    manifest = root / f"{source}_dirs.npy"
    folder_name = f"npy_{source}"
    folder = root / folder_name / "f435w"
    paths = []
    if manifest.exists():
        for entry in np.load(manifest, allow_pickle=True):
            stored = Path(str(entry))
            if folder_name in stored.parts:
                folder_index = len(stored.parts) - 1 - stored.parts[::-1].index(folder_name)
                stored = Path(*stored.parts[folder_index:])
            path = Path(abspath(root / stored))
            if not path.is_relative_to(folder):
                raise ValueError(f"Path {entry} in {manifest} must be under {folder}.")
            paths.append(path)
        if not paths:
            raise FileNotFoundError(f"No F435W GAL input chunks listed in {manifest}")
        if len(paths) != len(set(paths)):
            raise ValueError(f"Duplicate image paths in {manifest}.")
    else:
        for proposal in sorted(folder.iterdir()):
            if not proposal.is_dir():
                continue
            for visit in sorted(proposal.iterdir()):
                if not visit.is_dir() or field_type.get(f"{proposal.name}_{visit.name}") != "GAL":
                    continue
                paths.extend(path for path in sorted(visit.glob("*.npy")) if path.name != "sky.npy")
        if not paths:
            raise FileNotFoundError(f"No F435W GAL input chunks found in {folder}")

    cutoff = int(0.9 * len(paths))
    if split == "train":
        return paths[:cutoff]
    if split == "val":
        return paths[cutoff:]
    return paths


class ImageChunks(Dataset):
    def __init__(self, paths, training):
        self.paths, self.training = paths, training

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.paths[index]
        data = np.load(path, allow_pickle=False).astype(np.float32)
        image, mask = data[:2, 64:192, 64:192]
        ignore = data[2, 64:192, 64:192] if len(data) == 3 else np.zeros_like(mask)
        if image.shape != (128, 128):
            raise ValueError(f"Expected a full 128 by 128 crop from {path}.")
        sky_file = path.with_name("sky.npy")
        if self.training and sky_file.is_file():
            sky = np.load(sky_file)[int(path.name.split("_")[0]) - 1]
            image = image + np.float32(sky * np.random.uniform(-0.9, 3))
        targets = np.where(ignore > 0, np.float32(-1), mask)
        return torch.from_numpy(image[None]), torch.from_numpy(targets)


def load_split(root, split):
    if split not in {"train", "val", "test"}:
        raise ValueError(f"Unknown data split: {split}")
    return ImageChunks(paths_for(root, split), split == "train")
