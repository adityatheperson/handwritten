"""Comprehensive evaluation suite for the CNN handwritten digit classifier.

Usage:
    python -m evaluation.evaluate_classifier
    python -m evaluation.evaluate_classifier --checkpoint-path checkpoints/classifier_best.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from config import ClassifierConfig, DataConfig, PathConfig
from data.dataset import get_mnist_dataloaders
from models.classifier import DigitClassifierCNN
from utils.checkpoint import load_checkpoint
from utils.device import get_device, get_device_description
from utils.seed import set_seed
from utils.visualization import plot_confusion_matrix


def compute_classification_metrics(
    all_targets: np.ndarray,
    all_preds: np.ndarray,
    num_classes: int = 10,
) -> dict[str, Any]:
    """Calculate confusion matrix and per-class precision, recall, F1 score, and support."""
    conf_mat = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(all_targets, all_preds):
        conf_mat[int(t), int(p)] += 1

    per_class: dict[str, dict[str, float | int]] = {}
    precisions: list[float] = []
    recalls: list[float] = []
    f1_scores: list[float] = []

    for c in range(num_classes):
        tp = float(conf_mat[c, c])
        fp = float(conf_mat[:, c].sum() - tp)
        fn = float(conf_mat[c, :].sum() - tp)
        support = int(conf_mat[c, :].sum())

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (
            2.0 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )

        precisions.append(precision)
        recalls.append(recall)
        f1_scores.append(f1)

        per_class[str(c)] = {
            "digit": c,
            "precision": round(precision, 6),
            "recall": round(recall, 6),
            "f1_score": round(f1, 6),
            "support": support,
        }

    overall_acc = float((all_targets == all_preds).mean()) if all_targets.size > 0 else 0.0
    return {
        "accuracy": overall_acc,
        "macro_precision": float(np.mean(precisions)),
        "macro_recall": float(np.mean(recalls)),
        "macro_f1": float(np.mean(f1_scores)),
        "per_class": per_class,
        "confusion_matrix": conf_mat.tolist(),
    }


def _evaluate_split(
    model: DigitClassifierCNN,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    max_batches: int | None = None,
) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Run inference over a DataLoader and return ``(avg_loss, accuracy, targets, preds)``."""
    model.eval()
    running_loss = 0.0
    total = 0
    targets_list: list[np.ndarray] = []
    preds_list: list[np.ndarray] = []

    with torch.inference_mode():
        for batch_idx, (images, labels) in enumerate(loader):
            if max_batches is not None and batch_idx >= max_batches:
                break

            images = images.to(device)
            labels = labels.to(device)

            logits = model(images)
            loss = criterion(logits, labels)
            preds = logits.argmax(dim=1)

            bs = int(labels.size(0))
            running_loss += float(loss.item()) * bs
            total += bs

            targets_list.append(labels.detach().cpu().numpy())
            preds_list.append(preds.detach().cpu().numpy())

    all_targets = np.concatenate(targets_list, axis=0) if targets_list else np.array([], dtype=np.int64)
    all_preds = np.concatenate(preds_list, axis=0) if preds_list else np.array([], dtype=np.int64)
    avg_loss = running_loss / max(1, total)
    accuracy = float((all_targets == all_preds).mean()) if all_targets.size > 0 else 0.0
    return avg_loss, accuracy, all_targets, all_preds


def format_classifier_report(results: dict[str, Any]) -> str:
    """Format classifier evaluation metrics into a human-readable summary report."""
    lines = [
        "=" * 72,
        "CNN HANDWRITTEN DIGIT CLASSIFIER — EVALUATION REPORT",
        "=" * 72,
        f"Checkpoint        : {results['checkpoint_path']}",
        f"Device            : {results['device']}",
        f"Trained Epochs    : {results['checkpoint_epoch']}",
        "",
        "OVERALL SPLIT PERFORMANCE",
        "-" * 72,
        f"Training Split    : Accuracy = {results['train_accuracy'] * 100:6.2f}% | Cross-Entropy Loss = {results['train_loss']:.4f}",
        f"Validation Split  : Accuracy = {results['val_accuracy'] * 100:6.2f}% | Cross-Entropy Loss = {results['val_loss']:.4f}",
        f"Test Split        : Accuracy = {results['test_accuracy'] * 100:6.2f}% | Cross-Entropy Loss = {results['test_loss']:.4f}",
        "",
        f"Macro Precision   : {results['macro_precision'] * 100:6.2f}%",
        f"Macro Recall      : {results['macro_recall'] * 100:6.2f}%",
        f"Macro F1 Score    : {results['macro_f1'] * 100:6.2f}%",
        "",
        "PER-CLASS TEST METRICS",
        "-" * 72,
        f"{'Digit':<8}{'Precision':>12}{'Recall':>12}{'F1 Score':>12}{'Support':>12}",
        "-" * 72,
    ]

    for c_key, c_metrics in results["per_class"].items():
        lines.append(
            f"{c_key:<8}"
            f"{c_metrics['precision'] * 100:11.2f}%"
            f"{c_metrics['recall'] * 100:11.2f}%"
            f"{c_metrics['f1_score'] * 100:11.2f}%"
            f"{c_metrics['support']:12d}"
        )

    lines.extend(
        [
            "-" * 72,
            "",
            "CONFUSION MATRIX (Rows = True Digit, Columns = Predicted Digit)",
            "-" * 72,
        ]
    )
    conf_mat = np.array(results["confusion_matrix"], dtype=np.int64)
    header = "True\\Pred " + "".join(f"{i:6d}" for i in range(conf_mat.shape[1]))
    lines.append(header)
    for row_idx in range(conf_mat.shape[0]):
        row_str = f"   {row_idx:2d}     " + "".join(f"{val:6d}" for val in conf_mat[row_idx])
        lines.append(row_str)

    lines.append("=" * 72)
    return "\n".join(lines)


def evaluate_classifier(
    checkpoint_path: str | Path | None = None,
    batch_size: int = 128,
    device_name: str = "auto",
    seed: int = 42,
    output_dir: str | Path | None = None,
    max_batches: int | None = None,
) -> dict[str, Any]:
    """Evaluate a trained CNN classifier across train, validation, and test splits.

    Saves both machine-readable JSON (`evaluation_metrics.json`), a human-readable
    text report (`evaluation_report.txt`), and a confusion matrix heatmap PNG.
    """
    set_seed(seed)
    device = get_device(device_name)
    ckpt_path = Path(checkpoint_path) if checkpoint_path is not None else ClassifierConfig().checkpoint_path

    ckpt = load_checkpoint(ckpt_path, device=device)
    cfg_dict = ckpt.get("config", {})
    model = DigitClassifierCNN(
        in_channels=int(cfg_dict.get("in_channels", 1)),
        num_classes=int(cfg_dict.get("num_classes", 10)),
        image_size=int(cfg_dict.get("image_size", 28)),
        conv1_channels=int(cfg_dict.get("conv1_channels", 32)),
        conv2_channels=int(cfg_dict.get("conv2_channels", 64)),
        hidden_dim=int(cfg_dict.get("hidden_dim", 128)),
        dropout=float(cfg_dict.get("dropout", 0.3)),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    data_cfg = DataConfig(seed=seed)
    loaders = get_mnist_dataloaders(batch_size=batch_size, config=data_cfg)
    criterion = nn.CrossEntropyLoss()

    train_loss, train_acc, _, _ = _evaluate_split(
        model, loaders.train, criterion, device, max_batches=max_batches
    )
    val_loss, val_acc, _, _ = _evaluate_split(
        model, loaders.val, criterion, device, max_batches=max_batches
    )
    test_loss, test_acc, test_targets, test_preds = _evaluate_split(
        model, loaders.test, criterion, device, max_batches=max_batches
    )

    test_metrics = compute_classification_metrics(
        all_targets=test_targets,
        all_preds=test_preds,
        num_classes=model.num_classes,
    )

    target_out_dir = (
        Path(output_dir)
        if output_dir is not None
        else PathConfig().outputs_dir / "classifier"
    )
    target_out_dir.mkdir(parents=True, exist_ok=True)

    cm_path = plot_confusion_matrix(
        np.array(test_metrics["confusion_matrix"], dtype=np.int64),
        target_out_dir / "confusion_matrix.png",
    )

    results: dict[str, Any] = {
        "checkpoint_path": str(ckpt_path),
        "checkpoint_epoch": int(ckpt.get("epoch", 0)),
        "device": get_device_description(device),
        "train_loss": round(train_loss, 6),
        "train_accuracy": round(train_acc, 6),
        "val_loss": round(val_loss, 6),
        "val_accuracy": round(val_acc, 6),
        "test_loss": round(test_loss, 6),
        "test_accuracy": round(test_acc, 6),
        "macro_precision": round(test_metrics["macro_precision"], 6),
        "macro_recall": round(test_metrics["macro_recall"], 6),
        "macro_f1": round(test_metrics["macro_f1"], 6),
        "per_class": test_metrics["per_class"],
        "confusion_matrix": test_metrics["confusion_matrix"],
        "confusion_matrix_plot": str(cm_path),
    }

    json_path = target_out_dir / "evaluation_metrics.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    report_text = format_classifier_report(results)
    report_path = target_out_dir / "evaluation_report.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_text + "\n")

    print(report_text)
    print(f"[Classifier Eval] Saved metrics JSON to: {json_path}")
    print(f"[Classifier Eval] Saved text report to:  {report_path}")
    print(f"[Classifier Eval] Saved confusion matrix: {cm_path}")
    return results


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for ``python -m evaluation.evaluate_classifier``."""
    parser = argparse.ArgumentParser(
        description="Evaluate the trained CNN handwritten digit classifier."
    )
    default_cfg = ClassifierConfig()
    parser.add_argument(
        "--checkpoint-path",
        type=Path,
        default=default_cfg.checkpoint_path,
        help="Path to the trained classifier checkpoint",
    )
    parser.add_argument("--batch-size", type=int, default=128, help="Evaluation mini-batch size")
    parser.add_argument("--device", type=str, default="auto", help="Compute device (auto/cuda/mps/cpu)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for saving evaluation reports and plots",
    )
    parser.add_argument(
        "--max-batches",
        type=int,
        default=None,
        help="Optional cap on evaluated batches for quick smoke testing",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for ``python -m evaluation.evaluate_classifier``."""
    args = parse_args(argv)
    evaluate_classifier(
        checkpoint_path=args.checkpoint_path,
        batch_size=args.batch_size,
        device_name=args.device,
        seed=args.seed,
        output_dir=args.output_dir,
        max_batches=args.max_batches,
    )


if __name__ == "__main__":
    main()
