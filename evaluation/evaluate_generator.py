"""Comprehensive evaluation suite for the Conditional Variational Autoencoder (CVAE).

Evaluates:
- Validation & test reconstruction loss, KL divergence, and total loss
- Generated digit classifier agreement using the frozen CNN (at least 100 samples/digit)
- Per-class generation agreement and mean classifier confidence
- Intra-class image diversity via average pairwise pixel distance (L2 and L1)
- Original vs. reconstructed comparisons and generated sample grids

Usage:
    python -m evaluation.evaluate_generator
    python -m evaluation.evaluate_generator --samples-per-digit 100
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from config import ClassifierConfig, CVAEConfig, DataConfig, PathConfig
from data.dataset import get_mnist_dataloaders
from inference.generator import DigitGenerator
from inference.recognizer import DigitRecognizer
from training.train_generator import validate_cvae_epoch
from utils.checkpoint import load_checkpoint
from utils.device import get_device, get_device_description
from utils.seed import set_seed
from utils.visualization import plot_reconstructions, save_image_grid


def compute_pairwise_pixel_diversity(images_tensor: torch.Tensor) -> dict[str, float]:
    """Compute average pairwise Euclidean (L2) and Mean Absolute (L1) pixel distances.

    Args:
        images_tensor: Generated samples of shape ``(N, 1, H, W)`` or ``(N, H, W)`` in ``[0, 1]``.

    Returns:
        Dictionary with ``mean_pairwise_l2`` (across flattened 784-dim vectors) and
        ``mean_pairwise_l1_per_pixel`` (average absolute intensity difference per pixel).
    """
    n = int(images_tensor.shape[0])
    if n < 2:
        return {"mean_pairwise_l2": 0.0, "mean_pairwise_l1_per_pixel": 0.0}

    flat = images_tensor.detach().cpu().float().view(n, -1)
    num_pixels = flat.shape[1]

    # Compute pairwise distances over all N * (N - 1) / 2 unique pairs
    pdist_l2 = torch.pdist(flat, p=2.0)
    pdist_l1 = torch.pdist(flat, p=1.0) / float(num_pixels)

    return {
        "mean_pairwise_l2": float(pdist_l2.mean().item()),
        "mean_pairwise_l1_per_pixel": float(pdist_l1.mean().item()),
    }


def format_generator_report(results: dict[str, Any]) -> str:
    """Format CVAE evaluation metrics and methodological limitations into a human-readable report."""
    lines = [
        "=" * 78,
        "CONDITIONAL VARIATIONAL AUTOENCODER (CVAE) — EVALUATION REPORT",
        "=" * 78,
        f"CVAE Checkpoint       : {results['cvae_checkpoint_path']}",
        f"Classifier Checkpoint : {results['classifier_checkpoint_path']}",
        f"Device                : {results['device']}",
        f"Samples per Digit     : {results['samples_per_digit']} (Total: {results['total_generated_samples']})",
        f"Temperature           : {results['temperature']}",
        "",
        "1. RECONSTRUCTION & LATENT REGULARIZATION METRICS",
        "-" * 78,
        f"Validation Total Loss : {results['val_total_loss']:.4f} "
        f"(Recon BCE = {results['val_recon_loss']:.4f}, KL = {results['val_kl_loss']:.4f} nats)",
        f"Test Total Loss       : {results['test_total_loss']:.4f} "
        f"(Recon BCE = {results['test_recon_loss']:.4f}, KL = {results['test_kl_loss']:.4f} nats)",
        "",
        "2. FROZEN CNN CLASSIFIER AGREEMENT & INTRA-CLASS DIVERSITY",
        "-" * 78,
        f"Overall Classifier Agreement : {results['overall_agreement'] * 100:6.2f}% "
        f"({results['total_agreed_samples']}/{results['total_generated_samples']})",
        f"Mean Classifier Confidence   : {results['overall_mean_confidence'] * 100:6.2f}%",
        f"Mean Intra-Class Pairwise L2 : {results['overall_mean_pairwise_l2']:6.3f}",
        f"Mean Pairwise Pixel Diff (L1): {results['overall_mean_pairwise_l1']:6.4f}",
        "",
        "PER-DIGIT BREAKDOWN",
        "-" * 78,
        f"{'Digit':<8}{'Agreement':>13}{'Mean Conf':>13}{'Pairwise L2':>15}{'Pairwise L1':>15}{'Count':>10}",
        "-" * 78,
    ]

    for d_key, d_stats in results["per_class"].items():
        lines.append(
            f"{d_key:<8}"
            f"{d_stats['agreement'] * 100:12.2f}%"
            f"{d_stats['mean_confidence'] * 100:12.2f}%"
            f"{d_stats['mean_pairwise_l2']:15.3f}"
            f"{d_stats['mean_pairwise_l1_per_pixel']:15.4f}"
            f"{d_stats['num_samples']:10d}"
        )

    lines.extend(
        [
            "-" * 78,
            "",
            "3. METHODOLOGICAL LIMITATIONS OF GENERATIVE EVALUATION METRICS",
            "-" * 78,
            "- Classifier Agreement & Confidence Limitations:",
            "  High agreement with a frozen CNN classifier verifies that generated samples preserve",
            "  class-discriminative features recognized by the discriminator, but does NOT by itself",
            "  establish perceptual realism or natural handwriting variety. A generator suffering from",
            "  mode collapse—producing the exact same canonical digit template repeatedly—could achieve",
            "  100% classifier agreement and near-100% confidence while completely failing as a",
            "  generative distribution model.",
            "- Pairwise Pixel Distance Limitations:",
            "  Average pairwise Euclidean (L2) and L1 pixel distances confirm that latent sampling",
            "  produces non-identical images, guarding against trivial mode collapse. However, pixel-space",
            "  distances are sensitive to simple translational shifts or stroke thickness changes and",
            "  cannot distinguish meaningful stylistic diversity from blurry noise.",
            "- Holistic Interpretation:",
            "  Reliable assessment requires combining (a) held-out ELBO loss (reconstruction + KL),",
            "  (b) classifier agreement, (c) intra-class pairwise diversity, and (d) direct visual",
            "  inspection of reconstructions, sample grids, and latent space interpolations.",
            "=" * 78,
        ]
    )
    return "\n".join(lines)


def evaluate_generator(
    cvae_checkpoint_path: str | Path | None = None,
    classifier_checkpoint_path: str | Path | None = None,
    samples_per_digit: int = 100,
    temperature: float = 1.0,
    batch_size: int = 128,
    device_name: str = "auto",
    seed: int = 42,
    output_dir: str | Path | None = None,
    max_batches: int | None = None,
) -> dict[str, Any]:
    """Evaluate a trained CVAE using validation/test ELBO, frozen CNN agreement, and pixel diversity.

    Generates at least ``samples_per_digit`` samples per digit (default: 100, i.e., 1,000 total)
    and saves both human-readable and machine-readable evaluation artifacts.
    """
    if samples_per_digit < 1:
        raise ValueError(f"samples_per_digit must be >= 1, got {samples_per_digit}.")

    set_seed(seed)
    device = get_device(device_name)

    cvae_ckpt = Path(cvae_checkpoint_path) if cvae_checkpoint_path is not None else CVAEConfig().checkpoint_path
    clf_ckpt = (
        Path(classifier_checkpoint_path)
        if classifier_checkpoint_path is not None
        else ClassifierConfig().checkpoint_path
    )

    generator = DigitGenerator(checkpoint_path=cvae_ckpt, device=device)
    recognizer = DigitRecognizer(checkpoint_path=clf_ckpt, device=device)
    assert generator.model is not None

    ckpt_meta = load_checkpoint(cvae_ckpt, device=device)
    beta = float(ckpt_meta.get("config", {}).get("beta", 1.0))

    data_cfg = DataConfig(seed=seed)
    loaders = get_mnist_dataloaders(batch_size=batch_size, config=data_cfg)

    val_total, val_recon, val_kl, val_orig, val_rec, val_lbls = validate_cvae_epoch(
        model=generator.model,
        loader=loaders.val,
        device=device,
        beta=beta,
        max_batches=max_batches,
    )
    test_total, test_recon, test_kl, test_orig, test_rec, test_lbls = validate_cvae_epoch(
        model=generator.model,
        loader=loaders.test,
        device=device,
        beta=beta,
        max_batches=max_batches,
    )

    target_out_dir = (
        Path(output_dir)
        if output_dir is not None
        else PathConfig().outputs_dir / "cvae"
    )
    target_out_dir.mkdir(parents=True, exist_ok=True)

    recon_plot_path = plot_reconstructions(
        originals=test_orig,
        reconstructions=test_rec,
        labels=test_lbls,
        output_path=target_out_dir / "eval_reconstructions.png",
    )

    per_class: dict[str, dict[str, Any]] = {}
    total_generated = 0
    total_agreed = 0
    all_confidences: list[float] = []
    all_l2: list[float] = []
    all_l1: list[float] = []
    showcase_tensors: list[torch.Tensor] = []

    for digit in range(generator.num_classes):
        digit_seed = seed + digit * 1000
        samples = generator.generate(
            digit=digit,
            count=samples_per_digit,
            temperature=temperature,
            seed=digit_seed,
        )
        # Keep first 10 samples per digit for a 10x10 visual sample grid
        showcase_tensors.append(samples.tensors[: min(10, samples_per_digit)])

        batch_pred = recognizer.predict_batch(samples.tensors)
        preds_arr = np.array(batch_pred.digits, dtype=np.int64)
        confs_arr = np.array(batch_pred.confidences, dtype=np.float64)

        agreed_count = int((preds_arr == digit).sum())
        agreement = agreed_count / float(samples_per_digit)
        mean_conf = float(confs_arr.mean())

        diversity = compute_pairwise_pixel_diversity(samples.tensors)

        total_generated += samples_per_digit
        total_agreed += agreed_count
        all_confidences.append(mean_conf)
        all_l2.append(diversity["mean_pairwise_l2"])
        all_l1.append(diversity["mean_pairwise_l1_per_pixel"])

        per_class[str(digit)] = {
            "digit": digit,
            "num_samples": samples_per_digit,
            "agreed_samples": agreed_count,
            "agreement": round(agreement, 6),
            "mean_confidence": round(mean_conf, 6),
            "mean_pairwise_l2": round(diversity["mean_pairwise_l2"], 6),
            "mean_pairwise_l1_per_pixel": round(diversity["mean_pairwise_l1_per_pixel"], 6),
        }

    showcase_batch = torch.cat(showcase_tensors, dim=0)
    grid_cols = min(10, samples_per_digit)
    sample_grid_path = save_image_grid(
        showcase_batch,
        output_path=target_out_dir / "eval_generated_grid.png",
        nrow=grid_cols,
        padding=2,
        scale=2,
    )

    overall_agreement = total_agreed / max(1, total_generated)
    results: dict[str, Any] = {
        "cvae_checkpoint_path": str(cvae_ckpt),
        "classifier_checkpoint_path": str(clf_ckpt),
        "device": get_device_description(device),
        "samples_per_digit": samples_per_digit,
        "total_generated_samples": total_generated,
        "total_agreed_samples": total_agreed,
        "temperature": temperature,
        "beta": beta,
        "val_total_loss": round(val_total, 6),
        "val_recon_loss": round(val_recon, 6),
        "val_kl_loss": round(val_kl, 6),
        "test_total_loss": round(test_total, 6),
        "test_recon_loss": round(test_recon, 6),
        "test_kl_loss": round(test_kl, 6),
        "overall_agreement": round(overall_agreement, 6),
        "overall_mean_confidence": round(float(np.mean(all_confidences)), 6),
        "overall_mean_pairwise_l2": round(float(np.mean(all_l2)), 6),
        "overall_mean_pairwise_l1": round(float(np.mean(all_l1)), 6),
        "per_class": per_class,
        "reconstructions_plot": str(recon_plot_path),
        "generated_grid_plot": str(sample_grid_path),
        "limitations_note": (
            "High classifier agreement/confidence measures class recognizability, not realism or diversity. "
            "Pairwise pixel distance guards against mode collapse but must be interpreted alongside "
            "held-out ELBO loss and visual inspection."
        ),
    }

    json_path = target_out_dir / "evaluation_metrics.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    report_text = format_generator_report(results)
    report_path = target_out_dir / "evaluation_report.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_text + "\n")

    print(report_text)
    print(f"[CVAE Eval] Saved metrics JSON to:    {json_path}")
    print(f"[CVAE Eval] Saved text report to:     {report_path}")
    print(f"[CVAE Eval] Saved reconstructions to: {recon_plot_path}")
    print(f"[CVAE Eval] Saved generated grid to:  {sample_grid_path}")
    return results


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for ``python -m evaluation.evaluate_generator``."""
    parser = argparse.ArgumentParser(
        description="Evaluate the trained Conditional VAE generator using a frozen CNN classifier."
    )
    parser.add_argument(
        "--cvae-checkpoint",
        type=Path,
        default=CVAEConfig().checkpoint_path,
        help="Path to the trained CVAE checkpoint",
    )
    parser.add_argument(
        "--classifier-checkpoint",
        type=Path,
        default=ClassifierConfig().checkpoint_path,
        help="Path to the frozen CNN classifier checkpoint",
    )
    parser.add_argument(
        "--samples-per-digit",
        type=int,
        default=100,
        help="Number of samples generated per digit class (default: 100)",
    )
    parser.add_argument("--temperature", type=float, default=1.0, help="Latent sampling temperature")
    parser.add_argument("--batch-size", type=int, default=128, help="Evaluation mini-batch size")
    parser.add_argument("--device", type=str, default="auto", help="Compute device (auto/cuda/mps/cpu)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for saving evaluation reports and sample grids",
    )
    parser.add_argument(
        "--max-batches",
        type=int,
        default=None,
        help="Optional cap on evaluated batches for quick smoke testing",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for ``python -m evaluation.evaluate_generator``."""
    args = parse_args(argv)
    evaluate_generator(
        cvae_checkpoint_path=args.cvae_checkpoint,
        classifier_checkpoint_path=args.classifier_checkpoint,
        samples_per_digit=args.samples_per_digit,
        temperature=args.temperature,
        batch_size=args.batch_size,
        device_name=args.device,
        seed=args.seed,
        output_dir=args.output_dir,
        max_batches=args.max_batches,
    )


if __name__ == "__main__":
    main()
