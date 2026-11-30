"""Loss and evaluation metric for ECG."""

from collections import defaultdict

from torch import nn


METRIC = "one_minus_macro_f1"


loss = nn.CrossEntropyLoss()


def evaluate(model, batches):
    from sklearn.metrics import f1_score

    votes, labels = defaultdict(list), {}
    for inputs, targets, record_ids in batches:
        predictions = model(inputs).argmax(dim=1).tolist()
        for record, prediction, target in zip(record_ids.tolist(), predictions, targets.tolist()):
            votes[record].append(prediction)
            labels[record] = target
    from collections import Counter

    majority = [Counter(votes[record]).most_common(1)[0][0] for record in labels]
    return 1 - f1_score(list(labels.values()), majority, labels=range(4),
                        average="macro", zero_division=0)
