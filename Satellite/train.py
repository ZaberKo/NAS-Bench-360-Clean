"""Train on the train split and validate on the val split."""

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

import data
import metrics
import model as architecture


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def train_epoch(model, loader, optimizer, device):
    model.train()
    total = 0.0
    samples = 0
    for inputs, targets, *_ in loader:
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = metrics.loss(model(inputs), targets)
        if not torch.isfinite(loss):
            raise ValueError("Training loss is not finite.")
        loss.backward()
        optimizer.step()
        if hasattr(architecture, "after_step"):
            architecture.after_step(model)
        total += loss.item() * len(inputs)
        samples += len(inputs)
    return total / samples


@torch.inference_mode()
def validate(model, loader, device):
    model.eval()
    batches = (
        (inputs.to(device), targets.to(device), *extra)
        for inputs, targets, *extra in loader
    )
    if hasattr(metrics, "evaluate"):
        return float(metrics.evaluate(model, batches))
    correct = 0
    samples = 0
    for inputs, targets, *_ in batches:
        correct += (model(inputs).argmax(1) == targets).sum().item()
        samples += len(inputs)
    return 1 - correct / samples if samples else float("nan")


def make_loader(dataset, args, device, training):
    if not len(dataset):
        raise ValueError("The requested split is empty.")
    if training and getattr(architecture, "REQUIRES_BATCH_NORM", False) and len(dataset) < 2:
        raise ValueError("This model needs at least two training samples.")
    batch_size = args.batch_size
    if not training:
        batch_size = min(batch_size, getattr(metrics, "EVAL_BATCH_SIZE", batch_size))
    # ROCKET starts a Numba thread pool before the loader workers are started.
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=training, num_workers=args.workers,
        worker_init_fn=seed_worker if args.workers else None,
        multiprocessing_context="spawn" if args.workers else None,
        drop_last=training and getattr(architecture, "REQUIRES_BATCH_NORM", False)
        and len(dataset) % batch_size == 1 and len(dataset) > 1,
        pin_memory=device.type == "cuda",
    )


def write_validation_metrics(directory, score, epoch):
    result = {
        "primary": {metrics.METRIC: score},
        "auxiliary": {"split": "val", "best_epoch": epoch},
    }
    (directory / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--epochs", type=int, default=architecture.EPOCHS)
    parser.add_argument("--batch-size", type=int, default=architecture.BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=architecture.LEARNING_RATE)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=2)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if (min(args.epochs, args.batch_size) < 1 or args.workers < 0
            or not (math.isfinite(args.lr) and args.lr > 0)):
        parser.error("Use positive finite epochs, batch size and learning rate, and nonnegative workers.")
    if args.batch_size < 2 and getattr(architecture, "REQUIRES_BATCH_NORM", False):
        parser.error("This model needs at least two samples per training batch.")
    if (args.output_dir / "metrics.json").exists() or (args.output_dir / "checkpoint.pt").exists():
        parser.error("Use a fresh --output-dir for training.")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)

    train_data = data.load_split(args.data_root, "train")
    val_data = data.load_split(args.data_root, "val")
    fitted = architecture.prepare(train_data) if hasattr(architecture, "prepare") else {}
    if hasattr(architecture, "transform_dataset"):
        train_data = architecture.transform_dataset(train_data, fitted)
        val_data = architecture.transform_dataset(val_data, fitted)
    train_loader = make_loader(train_data, args, device, True)
    val_loader = make_loader(val_data, args, device, False)
    model = architecture.build_model(fitted).to(device)
    optimizer = architecture.make_optimizer(model, args.lr) if hasattr(architecture, "make_optimizer") else (
        torch.optim.Adam(model.parameters(), lr=args.lr)
    )
    scheduler = architecture.make_scheduler(optimizer, args.epochs) if hasattr(architecture, "make_scheduler") else None
    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output_dir / "checkpoint.pt"
    best = math.inf
    best_epoch = 0
    for epoch in range(1, args.epochs + 1):
        loss = train_epoch(model, train_loader, optimizer, device)
        score = validate(model, val_loader, device)
        if not math.isfinite(score):
            raise ValueError(f"{metrics.METRIC} on val is undefined.")
        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(score)
            else:
                scheduler.step()
        print(json.dumps({"epoch": epoch, "train_loss": loss, metrics.METRIC: score}), flush=True)
        if score < best:
            best = score
            best_epoch = epoch
            torch.save({"model": model.state_dict(), "fitted": fitted}, checkpoint)
    write_validation_metrics(args.output_dir, best, best_epoch)


if __name__ == "__main__":
    main()
