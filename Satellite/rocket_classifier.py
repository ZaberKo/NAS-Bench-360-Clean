"""Reference architecture for Satellite."""

import torch
from torch import nn

from rocket import RocketTransform, make_kernels


class RocketClassifier(nn.Module):
    def __init__(self, transform, mean, std, num_classes=24):
        super().__init__()
        self.transform = transform
        self.register_buffer("mean", mean.clone())
        self.register_buffer("std", std.clone())
        self.classifier = nn.Linear(mean.numel(), num_classes)
        nn.init.zeros_(self.classifier.weight)
        nn.init.zeros_(self.classifier.bias)

    @classmethod
    def from_training_data(cls, train_dataset, num_kernels=10_000, num_classes=24):
        sample = train_dataset.tensors[0][:2048]
        kernels = make_kernels(sample.shape[1], num_kernels)
        transform = RocketTransform(kernels["specs"], kernels["weights"], kernels["biases"])
        features = transform(sample)
        mean = features.mean(dim=0)
        std = features.std(dim=0, correction=0) + 1e-8
        return cls(transform, mean, std, num_classes=num_classes)

    @classmethod
    def from_checkpoint(cls, checkpoint):
        transform = RocketTransform.from_shapes(checkpoint["specs"], checkpoint["kernel_shapes"])
        num_features = checkpoint["model"]["mean"].numel()
        num_classes = checkpoint["model"]["classifier.bias"].numel()
        model = cls(transform, torch.empty(num_features), torch.empty(num_features), num_classes=num_classes)
        model.load_state_dict(checkpoint["model"])
        return model

    def forward(self, inputs):
        features = (self.transform(inputs) - self.mean) / self.std
        return self.classifier(features)
