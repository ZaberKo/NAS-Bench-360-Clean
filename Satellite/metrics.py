"""Loss and evaluation metric for Satellite."""

from torch import nn


METRIC = "error_rate"


loss = nn.CrossEntropyLoss()
