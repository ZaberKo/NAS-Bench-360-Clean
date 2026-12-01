"""Loss and evaluation metric for Cosmic."""

import torch
from torch.nn import functional as F


METRIC = "one_minus_auroc"


def loss(logits, targets):
    if logits.shape != targets.shape:
        raise ValueError(f"Expected logits shape {tuple(targets.shape)}, got {tuple(logits.shape)}.")
    valid = targets >= 0
    valid_logits = logits[valid]
    if not valid_logits.numel():
        return valid_logits.sum()
    return F.binary_cross_entropy_with_logits(valid_logits, targets[valid])


def evaluate(model, batches):
    positive_scores, negative_scores = [], []
    for inputs, targets, *_ in batches:
        logits = model(inputs)
        if logits.shape != targets.shape:
            raise ValueError(f"Expected logits shape {tuple(targets.shape)}, got {tuple(logits.shape)}.")
        valid = targets >= 0
        if not valid.any():
            continue
        batch_scores = logits[valid].detach().cpu()
        if not torch.isfinite(batch_scores).all():
            return float("nan")
        positive = targets[valid].detach().bool().cpu()
        positive_scores.append(batch_scores[positive])
        negative_scores.append(batch_scores[~positive])
    if not positive_scores:
        return float("nan")
    positives = torch.cat(positive_scores)
    negatives = torch.cat(negative_scores)
    if not positives.numel() or not negatives.numel():
        return float("nan")
    negatives = negatives.sort().values
    # The left and right ranks count strict wins twice and tied pairs once.
    ranks = torch.searchsorted(negatives, positives).sum().item()
    ranks += torch.searchsorted(negatives, positives, right=True).sum().item()
    return 1.0 - ranks / (2 * positives.numel() * negatives.numel())
