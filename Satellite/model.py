"""Reference architecture for Satellite."""

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset

from rocket import apply_kernels


BATCH_SIZE, EPOCHS, LEARNING_RATE = 256, 100, 0.001


NUM_KERNELS = 10_000


def make_kernels(length):
    sizes = np.random.choice([7, 9, 11], NUM_KERNELS).astype(np.int32)
    weights, bias = np.empty(sizes.sum()), np.random.uniform(-1, 1, NUM_KERNELS)
    dilation, padding = np.empty(NUM_KERNELS, dtype=np.int32), np.empty(NUM_KERNELS, dtype=np.int32)
    offset = 0
    for i, size in enumerate(sizes):
        taps = np.random.standard_normal(size)
        weights[offset:offset + size] = taps - taps.mean()
        offset += size
        dilation[i] = 2 ** np.random.uniform(0, np.log2((length - 1) / (size - 1)))
        padding[i] = (size - 1) * dilation[i] // 2 if np.random.randint(2) else 0
    return weights, sizes, bias, dilation, padding


def prepare(train_dataset):
    sample = train_dataset.normalized_rows(slice(0, 2048))
    kernels = make_kernels(sample.shape[1])
    features = apply_kernels(sample, kernels)
    return {
        "kernels": [torch.from_numpy(values) for values in kernels],
        "mean": torch.from_numpy(features.mean(0)),
        "std": torch.from_numpy(features.std(0) + 1e-8),
    }


class RocketFeatures(Dataset):
    def __init__(self, series, fitted):
        self.series = series
        self.kernels = tuple(values.numpy() for values in fitted["kernels"])
        self.mean = fitted["mean"].numpy()
        self.std = fitted["std"].numpy()

    def __len__(self):
        return len(self.series)

    def __getitems__(self, indices):
        inputs = self.series.normalized_rows(indices)
        features = apply_kernels(inputs, self.kernels)
        features = torch.from_numpy(((features - self.mean) / self.std).astype(np.float32))
        return list(zip(features, self.series.y[indices]))

    def __getitem__(self, index):
        return self.__getitems__([index])[0]


def transform_dataset(dataset, fitted):
    return RocketFeatures(dataset, fitted)


def build_model(fitted):
    classifier = nn.Linear(fitted["mean"].numel(), 24)
    nn.init.zeros_(classifier.weight)
    nn.init.zeros_(classifier.bias)
    return classifier
