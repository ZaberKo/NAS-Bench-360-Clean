"""Reference architecture for Satellite."""

import torch
from torch import nn

from rocket import RocketTransform, make_kernels


BATCH_SIZE, EPOCHS, LEARNING_RATE = 256, 100, 0.001


NUM_KERNELS = 10_000


def prepare(train_dataset):
    sample = train_dataset.tensors[0][:2048]
    kernels = make_kernels(sample.shape[1], NUM_KERNELS)
    transform = RocketTransform(kernels)
    features = transform(sample)
    return {
        "kernels": kernels,
        "mean": features.mean(dim=0),
        "std": features.std(dim=0, correction=0) + 1e-8,
    }


class RocketClassifier(nn.Module):
    def __init__(self, fitted):
        super().__init__()
        self.transform = RocketTransform(fitted["kernels"])
        self.register_buffer("mean", fitted["mean"].clone())
        self.register_buffer("std", fitted["std"].clone())
        self.classifier = nn.Linear(fitted["mean"].numel(), 24)
        nn.init.zeros_(self.classifier.weight)
        nn.init.zeros_(self.classifier.bias)

    def forward(self, inputs):
        features = (self.transform(inputs) - self.mean) / self.std
        return self.classifier(features)


def build_model(fitted):
    return RocketClassifier(fitted)
