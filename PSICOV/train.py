"""Train DeepCon on PSICOV / DeepCov distance prediction and evaluate on validation."""

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

import data
from deepcon import DeepCon


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def log_cosh_loss(predictions, targets):
    if predictions.shape != targets.shape:
        raise ValueError(f"Expected predictions shape {tuple(targets.shape)}, got {tuple(predictions.shape)}.")
    residual = predictions - targets
    return (residual + F.softplus(-2 * residual) - math.log(2)).mean()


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


def train_epoch(model, loader, optimizer, device):
    model.train()
    total_loss = 0.0
    total_samples = 0
    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = log_cosh_loss(model(inputs), targets)
        if not torch.isfinite(loss):
            raise ValueError("Training loss is not finite.")
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(inputs)
        total_samples += len(inputs)
    return total_loss / total_samples


@torch.inference_mode()
def evaluate(model, loader, device):
    """Return mean per-protein MAE on residue pairs with true distance <= 8 A and separation >= 24."""
    model.eval()
    errors = []
    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)
        predictions = tiled_prediction(model, inputs)
        predictions = ((predictions + predictions.transpose(1, 2)) / 2).clamp_min(0.01)
        targets, predictions = targets[:, 5:-5, 5:-5], predictions[:, 5:-5, 5:-5]
        for prediction, target in zip(predictions, targets):
            valid = (target <= 8).triu(diagonal=24)
            if valid.any():
                errors.append((prediction - target).abs()[valid].mean().item())
    return float(np.mean(errors)) if errors else float("nan")


def save_checkpoint(path, payload):
    tmp_path = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--epochs", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=2)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if (
        args.epochs < 1
        or args.batch_size < 1
        or args.workers < 0
        or not (math.isfinite(args.lr) and args.lr > 0)
    ):
        parser.error("Use positive finite epochs, batch size, and lr, and nonnegative workers.")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)

    train_data = data.load_split(args.data_root, "train")
    val_data = data.load_split(args.data_root, "val")
    if not len(train_data) or not len(val_data):
        raise ValueError("Train and val splits must be non-empty.")

    pin_memory = device.type == "cuda"
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_data, batch_size=args.batch_size, shuffle=True,
        num_workers=args.workers,
        worker_init_fn=seed_worker if args.workers else None,
        generator=generator, pin_memory=pin_memory,
    )
    # Validation proteins have variable lengths, so evaluate one protein at a time.
    val_loader = DataLoader(
        val_data, batch_size=1, shuffle=False,
        num_workers=args.workers, pin_memory=pin_memory,
    )

    model = DeepCon().to(device)
    optimizer = torch.optim.RMSprop(model.parameters(), lr=args.lr, alpha=0.9, eps=1e-7)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.output_dir / "checkpoint.pt"
    log_path = args.output_dir / "train.jsonl"

    best_score = math.inf
    best_epoch = 0
    with log_path.open("w", encoding="utf-8") as log_file:
        for epoch in range(1, args.epochs + 1):
            train_loss = train_epoch(model, train_loader, optimizer, device)
            val_mae = evaluate(model, val_loader, device)
            if not math.isfinite(val_mae):
                raise ValueError("Validation mae_8 is undefined.")

            record = {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_mae_8": val_mae,
            }
            log_file.write(json.dumps(record) + "\n")
            log_file.flush()
            print(
                f"Epoch {epoch}/{args.epochs} | train loss {train_loss:.6g} | "
                f"val mae_8 {val_mae:.6g}",
                flush=True,
            )

            if val_mae < best_score:
                best_score = val_mae
                best_epoch = epoch
                save_checkpoint(
                    checkpoint_path,
                    {
                        "epoch": epoch,
                        "model": model.state_dict(),
                        "val_mae_8": val_mae,
                    },
                )

    print(
        f"Best val mae_8 {best_score:.6g} at epoch {best_epoch} "
        f"(checkpoint: {checkpoint_path})",
        flush=True,
    )


if __name__ == "__main__":
    main()
