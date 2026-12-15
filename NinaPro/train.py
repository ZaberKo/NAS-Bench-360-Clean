"""Train AttentionModel on NinaPro DB5 and evaluate on the validation split."""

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
from attention_model import AttentionModel


def focal_loss(logits, targets):
    cross_entropy = F.cross_entropy(logits, targets, reduction="none")
    return (6 * (1 - (-cross_entropy).exp()).pow(3) * cross_entropy).mean()


def train_epoch(model, loader, optimizer, device):
    model.train()
    total_loss = 0.0
    total_samples = 0
    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = focal_loss(model(inputs), targets)
        if not torch.isfinite(loss):
            raise ValueError("Training loss is not finite.")
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(inputs)
        total_samples += len(inputs)
    return total_loss / total_samples


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    correct = 0
    total = 0
    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)
        logits = model(inputs)
        if not torch.isfinite(logits).all():
            return float("nan")
        correct += (logits.argmax(dim=1) == targets).sum().item()
        total += len(inputs)
    return 1.0 - correct / total if total else float("nan")


def save_checkpoint(path, payload):
    tmp_path = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--epochs", type=int, default=205)
    parser.add_argument("--batch-size", type=int, default=128, help="Training batch size (default: %(default)s).")
    parser.add_argument("--eval-batch-size", type=int, default=256, help="Evaluation batch size (default: %(default)s).")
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

    steps, features = train_data.tensors[0].shape[1:]
    model = AttentionModel(steps=steps, features=features).to(device)
    optimizer = torch.optim.RAdam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=min(1e-5, args.lr),
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.output_dir / "checkpoint.pt"
    log_path = args.output_dir / "train.jsonl"

    best_score = math.inf
    best_epoch = 0
    with log_path.open("w", encoding="utf-8") as log_file:
        for epoch in range(1, args.epochs + 1):
            lr = optimizer.param_groups[0]["lr"]
            train_loss = train_epoch(model, train_loader, optimizer, device)
            val_error = evaluate(model, val_loader, device)
            if not math.isfinite(val_error):
                raise ValueError("Validation error_rate is not finite.")
            scheduler.step()

            record = {
                "epoch": epoch,
                "lr": lr,
                "train_loss": train_loss,
                "val_error_rate": val_error,
            }
            log_file.write(json.dumps(record) + "\n")
            log_file.flush()
            print(
                f"Epoch {epoch}/{args.epochs} | lr {lr:.6g} | "
                f"train loss {train_loss:.6g} | val error_rate {val_error:.6g}",
                flush=True,
            )

            if val_error < best_score:
                best_score = val_error
                best_epoch = epoch
                save_checkpoint(
                    checkpoint_path,
                    {
                        "epoch": epoch,
                        "model": model.state_dict(),
                        "val_error_rate": val_error,
                    },
                )

    print(
        f"Best val error_rate {best_score:.6g} at epoch {best_epoch} "
        f"(checkpoint: {checkpoint_path})",
        flush=True,
    )


if __name__ == "__main__":
    main()
