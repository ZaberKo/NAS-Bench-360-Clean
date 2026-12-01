"""Loss and evaluation metric for FSD50k."""

import numpy as np
from torch import nn


METRIC = "one_minus_map"


EVAL_BATCH_SIZE = 1


loss = nn.BCEWithLogitsLoss()


def evaluate(model, batches):
    from sklearn.metrics import average_precision_score

    scores, labels = [], []
    for inputs, target, *_ in batches:
        scores.append(model(inputs.squeeze(0)).mean(0).sigmoid().detach().cpu().numpy())
        labels.append(target.squeeze(0).detach().cpu().numpy())
    if not labels:
        return float("nan")
    y_true, y_score = np.stack(labels), np.stack(scores)
    valid = y_true.sum(axis=0) > 0
    if not valid.any():
        return float("nan")
    return 1 - average_precision_score(y_true[:, valid], y_score[:, valid], average="macro")
