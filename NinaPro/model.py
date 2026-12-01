"""Reference architecture for NinaPro."""

import torch
from torch import nn


BATCH_SIZE, EPOCHS, LEARNING_RATE = 128, 205, 0.001


class AttentionModel(nn.Module):
    def __init__(self, steps, features):
        super().__init__()
        self.embed = nn.Sequential(nn.BatchNorm1d(steps, eps=1e-3, momentum=0.01),
                                   nn.Linear(features, 128), nn.Mish(), nn.LayerNorm(128))
        self.temporal = nn.Linear(steps, steps)
        sizes = (128, 500, 500, 2000)
        head = []
        for before, after in zip(sizes, sizes[1:]):
            head.extend((nn.Dropout(0.36), nn.Linear(before, after), nn.Mish(), nn.LayerNorm(after)))
        self.head = nn.Sequential(*head, nn.Linear(sizes[-1], 18))

    def forward(self, inputs):
        embedding = self.embed(inputs)
        weights = self.temporal(embedding.transpose(1, 2)).softmax(dim=-1).transpose(1, 2)
        return self.head((weights * embedding).sum(dim=1))


def make_optimizer(model, lr):
    return torch.optim.RAdam(model.parameters(), lr=lr)


def make_scheduler(optimizer, epochs):
    return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=1e-5)


def prepare(train_dataset):
    return {"shape": list(train_dataset.tensors[0].shape[1:])}


def build_model(fitted):
    return AttentionModel(*fitted["shape"])
