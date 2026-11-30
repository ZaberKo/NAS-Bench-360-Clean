"""Loss and evaluation metric for CIFAR100."""

from torch import nn


METRIC = "error_rate"


loss = nn.CrossEntropyLoss()
