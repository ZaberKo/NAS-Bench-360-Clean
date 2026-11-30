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
        scores.append(model(inputs.squeeze(0)).mean(0).sigmoid().cpu().numpy())
        labels.append(target.squeeze(0).cpu().numpy())
    return 1 - average_precision_score(np.stack(labels), np.stack(scores), average="macro")
