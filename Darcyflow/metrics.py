"""Loss and evaluation metric for Darcyflow."""


METRIC = "relative_l2"


def relative_errors(predictions, targets):
    errors = (predictions.squeeze(-1) - targets).flatten(1).norm(dim=1)
    return errors / targets.flatten(1).norm(dim=1).clamp_min(1e-12)


def loss(predictions, targets):
    return relative_errors(predictions, targets).mean()


def evaluate(model, batches):
    total, count = 0.0, 0
    for inputs, targets, *_ in batches:
        errors = relative_errors(model(inputs), targets)
        total += errors.sum().item()
        count += len(errors)
    return total / count
