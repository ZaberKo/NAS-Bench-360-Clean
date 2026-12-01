"""Loss and evaluation metric for Darcyflow."""


METRIC = "relative_l2"


def relative_errors(predictions, targets):
    if predictions.ndim == targets.ndim + 1 and predictions.shape[-1] == 1:
        predictions = predictions.squeeze(-1)
    if predictions.shape != targets.shape:
        raise ValueError(
            f"Expected predictions shape {tuple(targets.shape)} (or with trailing size-1 channel), "
            f"got {tuple(predictions.shape)}."
        )
    errors = (predictions - targets).flatten(1).norm(dim=1)
    return errors / targets.flatten(1).norm(dim=1).clamp_min(1e-12)


def loss(predictions, targets):
    return relative_errors(predictions, targets).mean()


def evaluate(model, batches):
    total, count = 0.0, 0
    for inputs, targets, *_ in batches:
        errors = relative_errors(model(inputs), targets)
        total += errors.sum().item()
        count += len(errors)
    return total / count if count else float("nan")
