"""Reference architecture for Cosmic."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.parametrizations import weight_norm


BATCH_SIZE, EPOCHS, LEARNING_RATE = 16, 50, 0.001


def conv_pair(before, after):
    return nn.Sequential(
        weight_norm(nn.Conv2d(before, after, 3, padding=1)), nn.ReLU(),
        weight_norm(nn.Conv2d(after, after, 3, padding=1)), nn.ReLU(),
    )


class DeepCRMask(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = conv_pair(1, 32)
        self.bottleneck = conv_pair(32, 64)
        self.upsample = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.decoder = conv_pair(64, 32)
        self.output = nn.Conv2d(32, 1, 1)

    def forward(self, inputs):
        skip = self.encoder(inputs)
        hidden = self.bottleneck(F.max_pool2d(skip, 2))
        up = self.upsample(hidden)
        return self.output(self.decoder(torch.cat([skip, up], dim=1))).squeeze(1)


def build_model(fitted):
    return DeepCRMask()
