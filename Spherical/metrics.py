"""Loss and evaluation metric for Spherical."""

from torch import nn


METRIC = "error_rate"


loss = nn.CrossEntropyLoss()
