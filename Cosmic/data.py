"""Load one dataset split for Cosmic."""

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from fields import field_type


def paths_for(root, split):
    source = "test" if split == "test" else "train"
    manifest = root / f"{source}_dirs.npy"
    if not manifest.exists():
        folder = root / f"npy_{source}" / "f435w"
        paths = []
        for proposal in sorted(folder.iterdir()):
            if not proposal.is_dir():
                continue
            for visit in sorted(proposal.iterdir()):
                if not visit.is_dir() or field_type.get(f"{proposal.name}_{visit.name}") != "GAL":
                    continue
                paths.extend(path.relative_to(root).as_posix()
                             for path in sorted(visit.glob("*.npy")) if path.name != "sky.npy")
        if not paths:
            raise FileNotFoundError(f"No F435W GAL input chunks found in {folder}")
        np.save(manifest, np.asarray(paths))

    paths = []
    for entry in np.load(manifest, allow_pickle=True):
        stored = Path(str(entry))
        tail = f"npy_{source}"
        if stored.is_absolute() and tail in stored.parts:
            relocated = root.joinpath(*stored.parts[stored.parts.index(tail):])
            if relocated.is_file():
                stored = relocated
        paths.append(stored if stored.is_absolute() else (
            stored if stored.is_file() else root / stored))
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
        targets = np.where(ignore > 0, -1, mask)
        return torch.from_numpy(image[None]), torch.from_numpy(targets)


def load_split(root, split):
    if split not in {"train", "val", "test"}:
        raise ValueError(f"Unknown data split: {split}")
    return ImageChunks(paths_for(root, split), split == "train")
