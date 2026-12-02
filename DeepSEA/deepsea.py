"""Reference architecture for DeepSEA."""

import torch
from torch import nn
from torch.nn import functional as F


class DeepSEA(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv1d(4, 320, 8, bias=False)
        self.conv2 = nn.Conv1d(320, 480, 8, bias=False)
        self.conv3 = nn.Conv1d(480, 960, 8, bias=False)
        self.dropout1 = nn.Dropout(0.2)
        self.dropout2 = nn.Dropout(0.5)
        self.hidden = nn.Linear(63 * 960, 925, bias=False)
        self.output = nn.Linear(925, 36, bias=False)

    def forward(self, x):
        x = self.dropout1(F.max_pool1d(self.conv1(F.pad(x, (3, 4))).relu(), 4, ceil_mode=True))
        # TensorFlow SAME pooling pads the 250 positions by one on each side.
        x = self.dropout1(F.max_pool1d(self.conv2(F.pad(x, (3, 4))).relu(), 4, padding=1))
        x = self.dropout2(self.conv3(F.pad(x, (3, 4))).relu())
        return self.output(self.hidden(x.transpose(1, 2).flatten(1)).relu())

    @torch.no_grad()
    def clamp_weights_(self, max_norm=0.9):
        for layer in (self.conv1, self.conv2, self.conv3, self.hidden, self.output):
            # Keras MaxNorm uses axis 0, which is the spatial axis for Conv1D.
            dimension = 2 if isinstance(layer, nn.Conv1d) else 1
            norms = layer.weight.norm(dim=dimension, keepdim=True)
            layer.weight.mul_(max_norm / norms.clamp_min(max_norm))
