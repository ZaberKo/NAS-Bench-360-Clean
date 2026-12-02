# Adapted from ROCKET by Angus Dempster, Francois Petitjean, Geoff Webb (GPL-3.0).
#
# @article{dempster_etal_2020,
#   author  = {Dempster, Angus and Petitjean, Fran\c{c}ois and Webb, Geoffrey I},
#   title   = {ROCKET: Exceptionally fast and accurate time classification using random convolutional kernels},
#   year    = {2020},
#   journal = {Data Mining and Knowledge Discovery},
#   doi     = {https://doi.org/10.1007/s10618-020-00701-z}
# }
#
# Modified to evaluate grouped random 1D convolutions directly in PyTorch so
# feature extraction runs on the active accelerator without materializing a
# multi-gigabyte feature cache.

"""Grouped PyTorch implementation of ROCKET random 1D convolution features."""

from collections import defaultdict

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def make_kernels(length, num_kernels=10_000):
    sizes = np.random.choice([7, 9, 11], num_kernels).astype(np.int32)
    biases = np.random.uniform(-1, 1, num_kernels).astype(np.float32)
    grouped = defaultdict(list)
    for i, size in enumerate(sizes):
        taps = np.random.standard_normal(size)
        weight = (taps - taps.mean()).astype(np.float32)
        dilation = int(2 ** np.random.uniform(0, np.log2((length - 1) / (size - 1))))
        padding = (int(size) - 1) * dilation // 2 if np.random.randint(2) else 0
        grouped[(int(size), dilation, padding)].append((weight, biases[i]))

    specs = []
    weights = []
    group_biases = []
    for key in sorted(grouped):
        _, dilation, padding = key
        items = grouped[key]
        specs.append((dilation, padding))
        weights.append(torch.from_numpy(np.stack([w for w, _ in items])[:, None, :]))
        group_biases.append(torch.tensor([b for _, b in items], dtype=torch.float32))
    return {"specs": specs, "weights": weights, "biases": group_biases}


class RocketTransform(nn.Module):
    def __init__(self, specs, weights, biases):
        super().__init__()
        self.specs = [tuple(spec) for spec in specs]
        for index, (weight, bias) in enumerate(zip(weights, biases)):
            self.register_buffer(f"weight_{index}", weight.clone())
            self.register_buffer(f"bias_{index}", bias.clone())

    @classmethod
    def from_shapes(cls, specs, kernel_shapes):
        weights = [torch.empty(shape) for shape in kernel_shapes]
        biases = [torch.empty(shape[0]) for shape in kernel_shapes]
        return cls(specs, weights, biases)

    def kernel_shapes(self):
        return [tuple(getattr(self, f"weight_{i}").shape) for i in range(len(self.specs))]

    @torch.no_grad()
    def forward(self, inputs):
        x = inputs.unsqueeze(1)
        features = []
        for index, (dilation, padding) in enumerate(self.specs):
            out = F.conv1d(
                x,
                getattr(self, f"weight_{index}"),
                getattr(self, f"bias_{index}"),
                dilation=dilation,
                padding=padding,
            )
            features.append((out > 0).to(out.dtype).mean(dim=-1))
            features.append(out.amax(dim=-1))
        return torch.cat(features, dim=1)
