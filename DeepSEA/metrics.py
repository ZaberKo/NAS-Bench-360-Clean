"""Loss and evaluation metric for DeepSEA."""

import numpy as np
from torch import nn


METRIC = "one_minus_auroc"


loss = nn.BCEWithLogitsLoss()


def evaluate(model, batches):
    from sklearn.metrics import roc_auc_score

    scores, labels = [], []
    for inputs, targets, *_ in batches:
        scores.append(model(inputs).cpu().numpy())
        labels.append(targets.cpu().numpy())
    scores, labels = np.concatenate(scores), np.concatenate(labels)
    valid = (labels.min(axis=0) != labels.max(axis=0))
    return 1 - roc_auc_score(labels[:, valid], scores[:, valid], average="macro")
