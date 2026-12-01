"""Load one dataset split for CIFAR100."""

from pathlib import Path

from torch.utils.data import Subset
from torchvision import datasets, transforms
from torchvision.datasets.utils import check_integrity


class CIFAR100Dataset(datasets.CIFAR100):
    def _check_integrity(self):
        # Torchvision checks both source files by default, even for train=True.
        folder = Path(self.root) / self.base_folder
        files = self.train_list if self.train else self.test_list
        return all(check_integrity(folder / filename, md5) for filename, md5 in files)


def load_split(root, split):
    if split not in {"train", "val", "test"}:
        raise ValueError(f"Unknown data split: {split}")
    normalize = transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))
    training = split == "train"
    ops = [transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip()] if training else []
    data = CIFAR100Dataset(root, train=split != "test", download=False,
                           transform=transforms.Compose([*ops, transforms.ToTensor(), normalize]))
    if split == "train":
        return Subset(data, range(40_000))
    if split == "val":
        return Subset(data, range(40_000, 50_000))
    return data
