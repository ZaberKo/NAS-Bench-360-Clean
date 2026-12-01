"""Loss and evaluation metric for Cosmic."""

import torch
from torch.nn import functional as F


METRIC = "one_minus_auroc"


def loss(logits, targets):
    if logits.shape != targets.shape:
        raise ValueError(f"Expected logits shape {tuple(targets.shape)}, got {tuple(logits.shape)}.")
    valid = targets >= 0
    if not valid.any():
        return logits.sum() * 0
    error = F.binary_cross_entropy_with_logits(logits, targets.clamp_min(0), reduction="none")
    return error[valid].mean()


def evaluate(model, batches):
    scores, labels = [], []
    for inputs, targets, *_ in batches:
        logits = model(inputs)
        if logits.shape != targets.shape:
            raise ValueError(f"Expected logits shape {tuple(targets.shape)}, got {tuple(logits.shape)}.")
        valid = targets >= 0
        if not valid.any():
            continue
        batch_scores = logits[valid].detach().float().cpu()
        if not torch.isfinite(batch_scores).all():
            return float("nan")
        scores.append(batch_scores)
        labels.append(targets[valid].detach().bool().cpu())
    if not scores:
        return float("nan")
    all_scores = torch.cat(scores)
    all_labels = torch.cat(labels)
    order = torch.argsort(all_scores)
    sorted_scores = all_scores[order]
    sorted_pos = all_labels[order].to(torch.float64)
    sorted_neg = 1.0 - sorted_pos
    total_pos = sorted_pos.sum()
    total_neg = sorted_neg.sum()
    if total_pos == 0 or total_neg == 0:
        return float("nan")
    cum_pos = sorted_pos.cumsum(0)
    cum_neg = sorted_neg.cumsum(0)
    tie_ends = torch.ones_like(sorted_scores, dtype=torch.bool)
    tie_ends[:-1] = sorted_scores[:-1] != sorted_scores[1:]
    end_idx = torch.nonzero(tie_ends, as_tuple=False).squeeze(1)
    zero = torch.zeros(1, dtype=torch.float64)
    group_cum_pos = cum_pos[end_idx]
    group_cum_neg = cum_neg[end_idx]
    group_pos = torch.diff(group_cum_pos, prepend=zero)
    group_neg = torch.diff(group_cum_neg, prepend=zero)
    auc = (group_pos * (group_cum_neg - 0.5 * group_neg)).sum() / (total_pos * total_neg)
    return 1.0 - auc.item()
