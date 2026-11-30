"""Loss and evaluation metric for Cosmic."""

import torch
from torch.nn import functional as F


METRIC = "one_minus_auroc"


HISTOGRAM_BINS = 16384


def loss(logits, targets):
    valid = targets >= 0
    error = F.binary_cross_entropy_with_logits(logits, targets.clamp_min(0), reduction="none")
    return (error * valid).sum() / valid.sum().clamp_min(1)


def evaluate(model, batches):
    # Accumulate pixel counts by score to keep memory independent of dataset size.
    counts = torch.zeros(2, HISTOGRAM_BINS, dtype=torch.float64)
    for inputs, targets, *_ in batches:
        prediction = model(inputs).sigmoid()
        valid = targets >= 0
        bins = (prediction[valid] * (HISTOGRAM_BINS - 1)).long().cpu()
        labels = targets[valid].long().cpu()
        index = bins + HISTOGRAM_BINS * labels
        counts += torch.bincount(index, minlength=2 * HISTOGRAM_BINS).reshape_as(counts)
    negatives, positives = counts
    auc = (positives * (negatives.cumsum(0) - negatives / 2)).sum()
    return 1 - (auc / (negatives.sum() * positives.sum())).item()
