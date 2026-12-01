"""Reference architecture for PSICOV."""

import torch
from torch import nn


BATCH_SIZE, EPOCHS, LEARNING_RATE = 8, 64, 0.001


class DeepCon(nn.Module):
    def __init__(self, width=16, blocks=128):
        super().__init__()
        self.input = nn.Sequential(nn.BatchNorm2d(57, eps=1e-3, momentum=0.01),
                                   nn.ReLU(), nn.Conv2d(57, width, 1))
        layers = []
        for i in range(blocks):
            dilation = (1, 2, 4)[i % 3]
            layers.append(nn.Sequential(
                nn.BatchNorm2d(width, eps=1e-3, momentum=0.01),
                nn.ReLU(), nn.Conv2d(width, width, 3, padding=1),
                nn.Dropout(0.3), nn.ReLU(),
                nn.Conv2d(width, width, 3, dilation=dilation, padding=dilation),
            ))
        self.blocks = nn.ModuleList(layers)
        self.output = nn.Sequential(nn.BatchNorm2d(width, eps=1e-3, momentum=0.01), nn.ReLU(),
                                    nn.Conv2d(width, 1, 3, padding=1), nn.ReLU())

    def forward(self, x):
        x = self.input(x)
        for block in self.blocks:
            x = x + block(x)
        return self.output(x).squeeze(1)


def make_optimizer(model, lr):
    return torch.optim.RMSprop(model.parameters(), lr=lr, alpha=0.9, eps=1e-7)


def build_model(fitted):
    return DeepCon()
