"""Training pipeline for the CNN handwritten digit classifier.

Usage:
    python -m training.train_classifier
    python -m training.train_classifier --epochs 10 --lr 0.001 --batch-size 64 --device auto
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from config import ClassifierConfig, DataConfig, PathConfig
from data.dataset import get_mnist_dataloaders
from models.classifier import DigitClassifierCNN
from utils.checkpoint import load_checkpoint, save_checkpoint
from utils.device import get_device, get_device_description
from utils.seed import set_seed
from utils.visualization import plot_classifier_history


def train_classifier_epoch(
    model: DigitClassifierCNN,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
    max_batches: int | None = None,
) -> tuple[float, float]:
    """Run one training epoch and return ``(average_loss, accuracy)``."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (images, labels) in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        batch_size = int(labels.size(0))
        running_loss += float(loss.item()) * batch_size
        preds = logits.argmax(dim=1)
        correct += int((preds == labels).sum().item())
        total += batch_size

    avg_loss = running_loss / max(1, total)
    accuracy = correct / max(1, total)
    return avg_loss, accuracy


def validate_classifier_epoch(
    model: DigitClassifierCNN,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    max_batches: int | None = None,
) -> tuple[float, float]:
    """Evaluate the classifier on a validation/test loader and return ``(average_loss, accuracy)``."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.inference_mode():
        for batch_idx, (images, labels) in enumerate(loader):
            if max_batches is not None and batch_idx >= max_batches:
                break

            images = images.to(device)
            labels = labels.to(device)

            logits = model(images)
            loss = criterion(logits, labels)

            batch_size = int(labels.size(0))
            running_loss += float(loss.item()) * batch_size
            preds = logits.argmax(dim=1)
            correct += int((preds == labels).sum().item())
            total += batch_size

    avg_loss = running_loss / max(1, total)
    accuracy = correct / max(1, total)
    return avg_loss, accuracy


def train_classifier(
    config: ClassifierConfig | None = None,
    data_config: DataConfig | None = None,
    path_config: PathConfig | None = None,
    resume_path: str | Path | None = None,
    max_batches: int | None = None,
) -> dict[str, Any]:
    """Train the CNN digit classifier with validation tracking, checkpointing, and TensorBoard logging.

    Args:
        config: Classifier architecture and training hyperparameters.
        data_config: Dataset splitting and loading parameters.
        path_config: Filesystem directory configuration.
        resume_path: Optional checkpoint path from which to resume interrupted training.
        max_batches: Optional cap on batches per epoch (useful for quick smoke tests).

    Returns:
        Dictionary containing training history, best validation accuracy, and saved artifact paths.
    """
    cfg = config or ClassifierConfig()
    d_cfg = data_config or DataConfig(seed=cfg.seed)
    p_cfg = path_config or PathConfig()
    p_cfg.ensure_dirs()

    set_seed(cfg.seed)
    device = get_device(cfg.device)
    print(f"[Classifier] Using compute device: {get_device_description(device)}")

    loaders = get_mnist_dataloaders(batch_size=cfg.batch_size, config=d_cfg)
    model = DigitClassifierCNN.from_config(cfg).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=cfg.learning_rate)

    history: dict[str, list[float]] = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
    }
    start_epoch = 1
    best_val_acc = -1.0

    if resume_path is not None:
        ckpt = load_checkpoint(resume_path, model=model, optimizer=optimizer, device=device)
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        saved_history = ckpt.get("history", {})
        for key in history:
            if key in saved_history:
                history[key] = list(saved_history[key])
        best_val_acc = float(ckpt.get("metrics", {}).get("best_val_acc", -1.0))
        print(
            f"[Classifier] Resumed from '{resume_path}' at epoch {start_epoch} "
            f"(best_val_acc={best_val_acc:.4f})."
        )

    best_ckpt_path = Path(cfg.checkpoint_path)
    last_ckpt_path = best_ckpt_path.with_name(f"{best_ckpt_path.stem}_last.pt")
    output_dir = p_cfg.outputs_dir / "classifier"
    output_dir.mkdir(parents=True, exist_ok=True)
    log_dir = p_cfg.logs_dir / "classifier"
    writer = SummaryWriter(log_dir=str(log_dir))

    for epoch in range(start_epoch, cfg.epochs + 1):
        t0 = time.time()
        train_loss, train_acc = train_classifier_epoch(
            model=model,
            loader=loaders.train,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            max_batches=max_batches,
        )
        val_loss, val_acc = validate_classifier_epoch(
            model=model,
            loader=loaders.val,
            criterion=criterion,
            device=device,
            max_batches=max_batches,
        )
        elapsed = time.time() - t0

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        writer.add_scalar("Loss/train", train_loss, epoch)
        writer.add_scalar("Loss/val", val_loss, epoch)
        writer.add_scalar("Accuracy/train", train_acc, epoch)
        writer.add_scalar("Accuracy/val", val_acc, epoch)

        is_best = val_acc > best_val_acc
        if is_best:
            best_val_acc = val_acc

        metrics = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "best_val_acc": best_val_acc,
        }

        save_checkpoint(
            path=last_ckpt_path,
            model=model,
            optimizer=optimizer,
            epoch=epoch,
            config=cfg.to_dict(),
            metrics=metrics,
            history=history,
            model_type="classifier",
        )

        if is_best:
            save_checkpoint(
                path=best_ckpt_path,
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                config=cfg.to_dict(),
                metrics=metrics,
                history=history,
                model_type="classifier",
            )

        marker = " *BEST*" if is_best else ""
        print(
            f"[Classifier] Epoch {epoch:02d}/{cfg.epochs:02d} ({elapsed:.1f}s) | "
            f"Train Loss: {train_loss:.4f}, Acc: {train_acc * 100:.2f}% | "
            f"Val Loss: {val_loss:.4f}, Acc: {val_acc * 100:.2f}%{marker}"
        )

    writer.flush()
    writer.close()

    curves_path = plot_classifier_history(history, output_dir / "training_curves.png")
    history_json_path = output_dir / "training_history.json"
    with open(history_json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "best_val_acc": best_val_acc,
                "config": cfg.to_dict(),
                "history": history,
            },
            f,
            indent=2,
        )

    print(f"[Classifier] Best validation accuracy: {best_val_acc * 100:.2f}%")
    print(f"[Classifier] Saved best checkpoint to: {best_ckpt_path}")
    print(f"[Classifier] Saved training curves to: {curves_path}")

    return {
        "best_val_acc": best_val_acc,
        "best_checkpoint_path": best_ckpt_path,
        "last_checkpoint_path": last_ckpt_path,
        "curves_path": curves_path,
        "history": history,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for classifier training."""
    parser = argparse.ArgumentParser(
        description="Train the CNN handwritten digit classifier on MNIST."
    )
    default_cfg = ClassifierConfig()
    parser.add_argument("--num-classes", type=int, default=default_cfg.num_classes, help="Number of classes (62 for Hybrid/Human Corpus, 47 for EMNIST Balanced, 10 for MNIST)")
    parser.add_argument("--dataset", type=str, default="hybrid_62", help="Dataset name (hybrid_62, human_handwriting, emnist_balanced, or mnist)")
    parser.add_argument("--epochs", type=int, default=default_cfg.epochs, help="Number of training epochs")
    parser.add_argument("--lr", type=float, default=default_cfg.learning_rate, help="Adam learning rate")
    parser.add_argument("--batch-size", type=int, default=default_cfg.batch_size, help="Mini-batch size")
    parser.add_argument("--hidden-dim", type=int, default=default_cfg.hidden_dim, help="Dense hidden dimension")
    parser.add_argument("--dropout", type=float, default=default_cfg.dropout, help="Dropout probability")
    parser.add_argument("--device", type=str, default=default_cfg.device, help="Compute device (auto/cuda/mps/cpu)")
    parser.add_argument("--seed", type=int, default=default_cfg.seed, help="Random seed")
    parser.add_argument(
        "--checkpoint-path",
        type=Path,
        default=default_cfg.checkpoint_path,
        help="Path to save the best model checkpoint",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Optional checkpoint path to resume interrupted training",
    )
    parser.add_argument(
        "--max-batches",
        type=int,
        default=None,
        help="Optional limit on batches per epoch for fast verification",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for ``python -m training.train_classifier``."""
    args = parse_args(argv)
    num_classes = 10 if args.dataset.lower() == "mnist" else args.num_classes
    cfg = ClassifierConfig(
        num_classes=num_classes,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        learning_rate=args.lr,
        batch_size=args.batch_size,
        epochs=args.epochs,
        seed=args.seed,
        device=args.device,
        checkpoint_path=args.checkpoint_path,
    )
    data_cfg = DataConfig(
        dataset_name=args.dataset,
        num_classes=num_classes,
        seed=args.seed,
    )
    train_classifier(
        config=cfg,
        data_config=data_cfg,
        resume_path=args.resume,
        max_batches=args.max_batches,
    )


if __name__ == "__main__":
    main()
