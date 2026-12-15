"""Train ResNet1D on ECG rhythm classification and evaluate on validation."""

import argparse
from collections import Counter, defaultdict
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch.nn import functional as F
from torch.utils.data import DataLoader

import data
from resnet1d import ResNet1D


def train_epoch(model, loader, optimizer, device):
    model.train()
    total_loss = 0.0
    total_samples = 0
    for inputs, targets, _ in loader:
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(inputs), targets)
        if not torch.isfinite(loss):
            raise ValueError("Training loss is not finite.")
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(inputs)
        total_samples += len(inputs)
    return total_loss / total_samples


@torch.inference_mode()
def evaluate(model, loader, device):
    """Return 1 - macro F1 across recordings after majority vote over windows."""
    model.eval()
    votes = defaultdict(list)
    labels = {}
    for inputs, targets, record_ids in loader:
        logits = model(inputs.to(device))
        if not torch.isfinite(logits).all():
            return float("nan")
        predictions = logits.argmax(dim=1).cpu().tolist()
        for record, prediction, target in zip(record_ids.tolist(), predictions, targets.tolist()):
            votes[record].append(prediction)
            labels[record] = target
    if not labels:
        return float("nan")
    majority = [Counter(votes[record]).most_common(1)[0][0] for record in labels]
    return float(
        1.0 - f1_score(list(labels.values()), majority, labels=range(4), average="macro", zero_division=0)
    )


def save_checkpoint(path, payload):
    tmp_path = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32, help="Training windows per batch (default: %(default)s).")
    parser.add_argument("--eval-batch-size", type=int, default=256, help="Evaluation windows per batch (default: %(default)s).")
    parser.add_argument("--lr", type=float, default=1e-4)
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

    model = ResNet1D(
        1, 128, 16, 2, 32, 48, 4, downsample_gap=6, increasefilter_gap=12, use_do=True,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=5e-4)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.output_dir / "checkpoint.pt"
    log_path = args.output_dir / "train.jsonl"

    best_score = math.inf
    best_epoch = 0
    with log_path.open("w", encoding="utf-8") as log_file:
        for epoch in range(1, args.epochs + 1):
            train_loss = train_epoch(model, train_loader, optimizer, device)
            val_score = evaluate(model, val_loader, device)
            if not math.isfinite(val_score):
                raise ValueError("Validation one_minus_macro_f1 is undefined.")

            record = {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_one_minus_macro_f1": val_score,
            }
            log_file.write(json.dumps(record) + "\n")
            log_file.flush()
            print(
                f"Epoch {epoch}/{args.epochs} | train loss {train_loss:.6g} | "
                f"val one_minus_macro_f1 {val_score:.6g}",
                flush=True,
            )

            if val_score < best_score:
                best_score = val_score
                best_epoch = epoch
                save_checkpoint(
                    checkpoint_path,
                    {
                        "epoch": epoch,
                        "model": model.state_dict(),
                        "val_one_minus_macro_f1": val_score,
                    },
                )

    print(
        f"Best val one_minus_macro_f1 {best_score:.6g} at epoch {best_epoch} "
        f"(checkpoint: {checkpoint_path})",
        flush=True,
    )


if __name__ == "__main__":
    main()
