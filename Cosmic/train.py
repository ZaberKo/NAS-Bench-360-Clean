"""Train DeepCRMask on Cosmic and evaluate on the validation split."""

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
from deepcr_mask import DeepCRMask


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def masked_bce_loss(logits, targets):
    if logits.shape != targets.shape:
        raise ValueError(f"Expected logits shape {tuple(targets.shape)}, got {tuple(logits.shape)}.")
    valid = targets >= 0
    valid_logits = logits[valid]
    if not valid_logits.numel():
        return valid_logits.sum()
    return F.binary_cross_entropy_with_logits(valid_logits, targets[valid])


def train_epoch(model, loader, optimizer, device):
    model.train()
    total_loss = 0.0
    total_samples = 0
    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = masked_bce_loss(model(inputs), targets)
        if not torch.isfinite(loss):
            raise ValueError("Training loss is not finite.")
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(inputs)
        total_samples += len(inputs)
    return total_loss / total_samples


@torch.inference_mode()
def evaluate(model, loader, device):
    """Return 1 - exact pixel AUROC over valid (non-ignored) pixels."""
    model.eval()
    positive_scores, negative_scores = [], []
    for inputs, targets in loader:
        logits = model(inputs.to(device))
        targets = targets.to(device)
        if logits.shape != targets.shape:
            raise ValueError(f"Expected logits shape {tuple(targets.shape)}, got {tuple(logits.shape)}.")
        valid = targets >= 0
        if not valid.any():
            continue
        batch_scores = logits[valid].detach().cpu()
        if not torch.isfinite(batch_scores).all():
            return float("nan")
        positive = targets[valid].detach().bool().cpu()
        positive_scores.append(batch_scores[positive])
        negative_scores.append(batch_scores[~positive])
    if not positive_scores:
        return float("nan")
    positives = torch.cat(positive_scores)
    negatives = torch.cat(negative_scores)
    if not positives.numel() or not negatives.numel():
        return float("nan")
    negatives = negatives.sort().values
    # Left and right searchsorted ranks count strict wins twice and ties once.
    ranks = torch.searchsorted(negatives, positives).sum().item()
    ranks += torch.searchsorted(negatives, positives, right=True).sum().item()
    return 1.0 - ranks / (2 * positives.numel() * negatives.numel())


def save_checkpoint(path, payload):
    tmp_path = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=16, help="Training batch size (default: %(default)s).")
    parser.add_argument("--eval-batch-size", type=int, default=16, help="Evaluation batch size (default: %(default)s).")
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
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_data, batch_size=args.batch_size, shuffle=True,
        num_workers=args.workers,
        worker_init_fn=seed_worker if args.workers else None,
        generator=generator, pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_data, batch_size=args.eval_batch_size, shuffle=False, drop_last=False,
        num_workers=args.workers, pin_memory=pin_memory,
    )

    model = DeepCRMask().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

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
                raise ValueError("Validation one_minus_auroc is undefined.")

            record = {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_one_minus_auroc": val_score,
            }
            log_file.write(json.dumps(record) + "\n")
            log_file.flush()
            print(
                f"Epoch {epoch}/{args.epochs} | train loss {train_loss:.6g} | "
                f"val one_minus_auroc {val_score:.6g}",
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
                        "val_one_minus_auroc": val_score,
                    },
                )

    print(
        f"Best val one_minus_auroc {best_score:.6g} at epoch {best_epoch} "
        f"(checkpoint: {checkpoint_path})",
        flush=True,
    )


if __name__ == "__main__":
    main()
