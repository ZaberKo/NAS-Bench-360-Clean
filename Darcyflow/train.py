"""Train DarcyFNO on Darcy Flow and evaluate on the validation split."""

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

import data
from darcy_fno import DarcyFNO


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


def train_epoch(model, loader, optimizer, device):
    model.train()
    total_loss = 0.0
    total_samples = 0
    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad(set_to_none=True)
        # Sum per-sample relative L2 errors within each batch as in the reference FNO recipe.
        loss = relative_errors(model(inputs), targets).sum()
        if not torch.isfinite(loss):
            raise ValueError("Training loss is not finite.")
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        total_samples += len(inputs)
    return total_loss / total_samples


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    total, count = 0.0, 0
    for inputs, targets in loader:
        errors = relative_errors(model(inputs.to(device)), targets.to(device))
        total += errors.sum().item()
        count += len(errors)
    return total / count if count else float("nan")


def save_checkpoint(path, payload):
    tmp_path = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=20, help="Training batch size (default: %(default)s).")
    parser.add_argument("--eval-batch-size", type=int, default=20, help="Evaluation batch size (default: %(default)s).")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=2)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if (
        args.epochs < 1
        or args.batch_size < 1
        or args.eval_batch_size < 1
        or args.workers < 0
        or not (math.isfinite(args.lr) and args.lr > 0)
    ):
        parser.error("Use positive epochs, batch sizes and learning rate, and nonnegative workers.")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)

    train_data = data.load_split(args.data_root, "train")
    val_data = data.load_split(args.data_root, "val")
    if not len(train_data) or not len(val_data):
        raise ValueError("Train and val splits must be non-empty.")

    pin_memory = device.type == "cuda"
    train_loader = DataLoader(
        train_data, batch_size=args.batch_size, shuffle=True,
        num_workers=args.workers, pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_data, batch_size=args.eval_batch_size, shuffle=False, drop_last=False,
        num_workers=args.workers, pin_memory=pin_memory,
    )

    model = DarcyFNO.from_training_data(train_data).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=100, gamma=0.5)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.output_dir / "checkpoint.pt"
    log_path = args.output_dir / "train.jsonl"

    best_score = math.inf
    best_epoch = 0
    with log_path.open("w", encoding="utf-8") as log_file:
        for epoch in range(1, args.epochs + 1):
            lr = optimizer.param_groups[0]["lr"]
            train_loss = train_epoch(model, train_loader, optimizer, device)
            val_l2 = evaluate(model, val_loader, device)
            if not math.isfinite(val_l2):
                raise ValueError("Validation relative_l2 is not finite.")
            scheduler.step()

            record = {
                "epoch": epoch,
                "lr": lr,
                "train_loss": train_loss,
                "val_relative_l2": val_l2,
            }
            log_file.write(json.dumps(record) + "\n")
            log_file.flush()
            print(
                f"Epoch {epoch}/{args.epochs} | lr {lr:.6g} | "
                f"train loss {train_loss:.6g} | val relative_l2 {val_l2:.6g}",
                flush=True,
            )

            if val_l2 < best_score:
                best_score = val_l2
                best_epoch = epoch
                save_checkpoint(
                    checkpoint_path,
                    {
                        "epoch": epoch,
                        "model": model.state_dict(),
                        "val_relative_l2": val_l2,
                    },
                )

    print(
        f"Best val relative_l2 {best_score:.6g} at epoch {best_epoch} "
        f"(checkpoint: {checkpoint_path})",
        flush=True,
    )


if __name__ == "__main__":
    main()
