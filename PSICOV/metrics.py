"""Loss and evaluation metric for PSICOV."""

import numpy as np
from torch.nn import functional as F


METRIC = "mae_8"


EVAL_BATCH_SIZE = 1


def loss(predictions, targets):
    if predictions.shape != targets.shape:
        raise ValueError(f"Expected predictions shape {tuple(targets.shape)}, got {tuple(predictions.shape)}.")
    residual = predictions - targets
    return (residual + F.softplus(-2 * residual) - np.log(2)).mean()


def tiled_prediction(model, inputs, tile=128):
    size = inputs.shape[-1]
    padded_size = ((size + tile - 1) // tile) * tile
    inputs = F.pad(inputs, (0, padded_size - size, 0, padded_size - size))
    output = inputs.new_empty((len(inputs), padded_size, padded_size))
    for row in range(0, padded_size, tile):
        for col in range(0, padded_size, tile):
            output[:, row:row + tile, col:col + tile] = model(
                inputs[:, :, row:row + tile, col:col + tile]
            )
    return output[:, :size, :size]


def evaluate(model, batches):
    errors = []
    for inputs, targets, *_ in batches:
        predictions = tiled_prediction(model, inputs)
        predictions = ((predictions + predictions.transpose(1, 2)) / 2).clamp_min(0.01)
        targets, predictions = targets[:, 5:-5, 5:-5], predictions[:, 5:-5, 5:-5]
        for prediction, target in zip(predictions, targets):
            valid = (target <= 8).triu(diagonal=24)
            if valid.any():
                errors.append((prediction - target).abs()[valid].mean().item())
    return np.mean(errors) if errors else float("nan")
