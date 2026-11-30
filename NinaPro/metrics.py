"""Loss and evaluation metric for NinaPro."""

from torch.nn import functional as F


METRIC = "error_rate"


def loss(logits, targets):
    cross_entropy = F.cross_entropy(logits, targets, reduction="none")
    return (6 * (1 - (-cross_entropy).exp()).pow(3) * cross_entropy).mean()
