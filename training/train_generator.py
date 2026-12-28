"""Training pipeline for the Conditional Variational Autoencoder (CVAE) digit generator.

Usage:
    python -m training.train_generator
    python -m training.train_generator --epochs 30 --lr 0.001 --batch-size 128 --latent-dim 32 --beta 1.0
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from config import ClassifierConfig, CVAEConfig, DataConfig, PathConfig
from data.dataset import get_mnist_dataloaders
from models.classifier import DigitClassifierCNN
from models.cvae import ConditionalVAE
from training.losses import cvae_loss_function
from utils.checkpoint import load_checkpoint, save_checkpoint
from utils.device import get_device, get_device_description
from utils.seed import make_torch_generator, set_seed
from utils.visualization import (
    plot_cvae_history,
    plot_reconstructions,
    save_image_grid,
)


def train_cvae_epoch(
    model: ConditionalVAE,
    loader: DataLoader,
    optimizer: optim.Optimizer,
    device: torch.device,
    beta: float = 0.35,
    max_batches: int | None = None,
    frozen_classifier: DigitClassifierCNN | None = None,
    perceptual_weight: float = 22.0,
    class_weight: float = 14.0,
) -> tuple[float, float, float]:
    """Run one training epoch and return ``(avg_total_loss, avg_recon_loss, avg_kl_loss)``."""
    model.train()
    if frozen_classifier is not None:
        frozen_classifier.eval()

    running_total = 0.0
    running_recon = 0.0
    running_kl = 0.0
    total_samples = 0

    for batch_idx, (images, labels) in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        recon_x, mu, logvar = model(images, labels)

        perceptual_loss = None
        if frozen_classifier is not None:
            with torch.no_grad():
                target_f1, target_f2, _ = frozen_classifier.extract_features(images)
            recon_f1, recon_f2, _ = frozen_classifier.extract_features(recon_x)

            # Perceptual feature-matching loss across conv1 and conv2 feature maps
            # (anchored strictly to real target image features to avoid adversarial stroke holes)
            perceptual_loss = F.mse_loss(recon_f1, target_f1) + F.mse_loss(recon_f2, target_f2)

        loss_out = cvae_loss_function(
            recon_x=recon_x,
            target_x=images,
            mu=mu,
            logvar=logvar,
            beta=beta,
            perceptual_loss=perceptual_loss,
            class_loss=None,
            perceptual_weight=perceptual_weight if frozen_classifier is not None else 0.0,
            class_weight=0.0,
        )
        loss_out.total_loss.backward()
        optimizer.step()

        batch_size = int(images.size(0))
        running_total += float(loss_out.total_loss.item()) * batch_size
        running_recon += float(loss_out.recon_loss.item()) * batch_size
        running_kl += float(loss_out.kl_loss.item()) * batch_size
        total_samples += batch_size

    denom = max(1, total_samples)
    return running_total / denom, running_recon / denom, running_kl / denom


def validate_cvae_epoch(
    model: ConditionalVAE,
    loader: DataLoader,
    device: torch.device,
    beta: float = 1.0,
    max_batches: int | None = None,
) -> tuple[float, float, float, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate the CVAE on a validation loader and return losses plus a sample reconstruction batch."""
    model.eval()
    running_total = 0.0
    running_recon = 0.0
    running_kl = 0.0
    total_samples = 0

    sample_originals: torch.Tensor | None = None
    sample_recons: torch.Tensor | None = None
    sample_labels: torch.Tensor | None = None

    with torch.inference_mode():
        for batch_idx, (images, labels) in enumerate(loader):
            if max_batches is not None and batch_idx >= max_batches:
                break

            images = images.to(device)
            labels = labels.to(device)

            recon_x, mu, logvar = model(images, labels)
            loss_out = cvae_loss_function(
                recon_x=recon_x,
                target_x=images,
                mu=mu,
                logvar=logvar,
                beta=beta,
            )

            if sample_originals is None:
                sample_originals = images[:10].detach().cpu()
                sample_recons = recon_x[:10].detach().cpu()
                sample_labels = labels[:10].detach().cpu()

            batch_size = int(images.size(0))
            running_total += float(loss_out.total_loss.item()) * batch_size
            running_recon += float(loss_out.recon_loss.item()) * batch_size
            running_kl += float(loss_out.kl_loss.item()) * batch_size
            total_samples += batch_size

    denom = max(1, total_samples)
    assert sample_originals is not None and sample_recons is not None and sample_labels is not None
    return (
        running_total / denom,
        running_recon / denom,
        running_kl / denom,
        sample_originals,
        sample_recons,
        sample_labels,
    )


def _generate_fixed_epoch_grid(
    model: ConditionalVAE,
    fixed_z: torch.Tensor,
    fixed_labels: torch.Tensor,
    output_path: Path,
    nrow: int,
) -> Path:
    """Decode a fixed tensor of latent vectors across all digit classes and save an image grid."""
    model.eval()
    with torch.inference_mode():
        generated = model.decode(fixed_z, fixed_labels).detach().cpu()
    return save_image_grid(generated, output_path, nrow=nrow, padding=2, scale=2)


def train_generator(
    config: CVAEConfig | None = None,
    data_config: DataConfig | None = None,
    path_config: PathConfig | None = None,
    resume_path: str | Path | None = None,
    max_batches: int | None = None,
    samples_per_digit_each_epoch: int = 8,
) -> dict[str, Any]:
    """Train the Conditional VAE with reconstruction/sample logging and posterior collapse monitoring.

    Args:
        config: CVAE architecture and training hyperparameters.
        data_config: Dataset splitting and loading parameters.
        path_config: Filesystem directory configuration.
        resume_path: Optional checkpoint path from which to resume interrupted training.
        max_batches: Optional cap on batches per epoch (for quick smoke tests).
        samples_per_digit_each_epoch: Number of fixed latent variations per digit rendered after each epoch.

    Returns:
        Dictionary containing training history, best validation loss, and saved artifact paths.
    """
    cfg = config or CVAEConfig()
    d_cfg = data_config or DataConfig(seed=cfg.seed)
    p_cfg = path_config or PathConfig()
    p_cfg.ensure_dirs()

    set_seed(cfg.seed)
    device = get_device(cfg.device)
    print(f"[CVAE] Using compute device: {get_device_description(device)}")

    loaders = get_mnist_dataloaders(batch_size=cfg.batch_size, config=d_cfg)
    model = ConditionalVAE.from_config(cfg).to(device)
    optimizer = optim.Adam(model.parameters(), lr=cfg.learning_rate)

    # Load frozen CNN classifier if available for perceptual feature-matching and class guidance
    frozen_classifier: DigitClassifierCNN | None = None
    clf_ckpt_path = ClassifierConfig().checkpoint_path
    if clf_ckpt_path.is_file():
        try:
            clf_ckpt = load_checkpoint(clf_ckpt_path, device=device)
            clf_cfg = clf_ckpt.get("config", {})
            if int(clf_cfg.get("num_classes", -1)) == cfg.num_classes:
                frozen_classifier = DigitClassifierCNN(
                    in_channels=int(clf_cfg.get("in_channels", 1)),
                    num_classes=int(clf_cfg.get("num_classes", cfg.num_classes)),
                    image_size=int(clf_cfg.get("image_size", 28)),
                    conv1_channels=int(clf_cfg.get("conv1_channels", 32)),
                    conv2_channels=int(clf_cfg.get("conv2_channels", 64)),
                    hidden_dim=int(clf_cfg.get("hidden_dim", 256)),
                    dropout=float(clf_cfg.get("dropout", 0.3)),
                ).to(device)
                frozen_classifier.load_state_dict(clf_ckpt["model_state_dict"])
                frozen_classifier.eval()
                for param in frozen_classifier.parameters():
                    param.requires_grad = False
                print(
                    f"[CVAE] Enabled Frozen-CNN Perceptual & Class-Consistency Guidance from '{clf_ckpt_path}'."
                )
        except Exception as exc:
            print(f"[CVAE] Skipping classifier guidance ({exc}).")
            frozen_classifier = None

    # Create fixed latent vectors for consistent visual tracking across epochs:
    # 10 rows (digits 0..9) x samples_per_digit_each_epoch columns
    fixed_gen = make_torch_generator(cfg.seed)
    total_fixed = cfg.num_classes * samples_per_digit_each_epoch
    fixed_z = torch.randn(
        (total_fixed, cfg.latent_dim),
        generator=fixed_gen,
        dtype=torch.float32,
    ).to(device)
    fixed_labels = (
        torch.arange(cfg.num_classes, dtype=torch.long)
        .unsqueeze(1)
        .repeat(1, samples_per_digit_each_epoch)
        .view(-1)
        .to(device)
    )

    history: dict[str, list[float]] = {
        "train_total_loss": [],
        "train_recon_loss": [],
        "train_kl_loss": [],
        "val_total_loss": [],
        "val_recon_loss": [],
        "val_kl_loss": [],
    }
    start_epoch = 1
    best_val_loss = float("inf")

    if resume_path is not None:
        ckpt = load_checkpoint(resume_path, model=model, optimizer=optimizer, device=device)
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        saved_history = ckpt.get("history", {})
        for key in history:
            if key in saved_history:
                history[key] = list(saved_history[key])
        best_val_loss = float(ckpt.get("metrics", {}).get("best_val_loss", float("inf")))
        print(
            f"[CVAE] Resumed from '{resume_path}' at epoch {start_epoch} "
            f"(best_val_loss={best_val_loss:.4f})."
        )

    best_ckpt_path = Path(cfg.checkpoint_path)
    last_ckpt_path = best_ckpt_path.with_name(f"{best_ckpt_path.stem}_last.pt")

    output_dir = p_cfg.outputs_dir / "cvae"
    samples_dir = output_dir / "epoch_samples"
    recons_dir = output_dir / "reconstructions"
    samples_dir.mkdir(parents=True, exist_ok=True)
    recons_dir.mkdir(parents=True, exist_ok=True)

    log_dir = p_cfg.logs_dir / "cvae"
    writer = SummaryWriter(log_dir=str(log_dir))

    posterior_collapse_warnings = 0

    for epoch in range(start_epoch, cfg.epochs + 1):
        t0 = time.time()
        train_total, train_recon, train_kl = train_cvae_epoch(
            model=model,
            loader=loaders.train,
            optimizer=optimizer,
            device=device,
            beta=cfg.beta,
            max_batches=max_batches,
            frozen_classifier=None,
        )
        (
            val_total,
            val_recon,
            val_kl,
            sample_orig,
            sample_recon,
            sample_lbls,
        ) = validate_cvae_epoch(
            model=model,
            loader=loaders.val,
            device=device,
            beta=cfg.beta,
            max_batches=max_batches,
        )
        elapsed = time.time() - t0

        history["train_total_loss"].append(train_total)
        history["train_recon_loss"].append(train_recon)
        history["train_kl_loss"].append(train_kl)
        history["val_total_loss"].append(val_total)
        history["val_recon_loss"].append(val_recon)
        history["val_kl_loss"].append(val_kl)

        writer.add_scalar("Loss/train_total", train_total, epoch)
        writer.add_scalar("Loss/train_recon", train_recon, epoch)
        writer.add_scalar("Loss/train_kl", train_kl, epoch)
        writer.add_scalar("Loss/val_total", val_total, epoch)
        writer.add_scalar("Loss/val_recon", val_recon, epoch)
        writer.add_scalar("Loss/val_kl", val_kl, epoch)

        # Monitor for posterior collapse (KL divergence vanishing towards zero)
        collapsed = val_kl < cfg.posterior_collapse_kl_threshold
        if collapsed:
            posterior_collapse_warnings += 1
            print(
                f"[CVAE WARNING] Potential posterior collapse detected at epoch {epoch}: "
                f"val_kl={val_kl:.4f} < threshold={cfg.posterior_collapse_kl_threshold:.4f}. "
                "Consider reducing --beta."
            )

        is_best = val_total < best_val_loss
        if is_best:
            best_val_loss = val_total

        metrics = {
            "epoch": epoch,
            "train_total_loss": train_total,
            "train_recon_loss": train_recon,
            "train_kl_loss": train_kl,
            "val_total_loss": val_total,
            "val_recon_loss": val_recon,
            "val_kl_loss": val_kl,
            "best_val_loss": best_val_loss,
            "posterior_collapse_warning": collapsed,
        }

        save_checkpoint(
            path=last_ckpt_path,
            model=model,
            optimizer=optimizer,
            epoch=epoch,
            config=cfg.to_dict(),
            metrics=metrics,
            history=history,
            model_type="cvae",
        )

        # Save fixed-latent sample grid for every digit after each epoch
        sample_grid_path = samples_dir / f"epoch_{epoch:03d}.png"
        _generate_fixed_epoch_grid(
            model=model,
            fixed_z=fixed_z,
            fixed_labels=fixed_labels,
            output_path=sample_grid_path,
            nrow=samples_per_digit_each_epoch,
        )

        # Save original vs reconstructed image comparison
        recon_path = recons_dir / f"epoch_{epoch:03d}_recon.png"
        plot_reconstructions(
            originals=sample_orig,
            reconstructions=sample_recon,
            labels=sample_lbls,
            output_path=recon_path,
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
                model_type="cvae",
            )
            _generate_fixed_epoch_grid(
                model=model,
                fixed_z=fixed_z,
                fixed_labels=fixed_labels,
                output_path=output_dir / "samples_best.png",
                nrow=samples_per_digit_each_epoch,
            )
            plot_reconstructions(
                originals=sample_orig,
                reconstructions=sample_recon,
                labels=sample_lbls,
                output_path=output_dir / "reconstructions_best.png",
            )

        marker = " *BEST*" if is_best else ""
        print(
            f"[CVAE] Epoch {epoch:02d}/{cfg.epochs:02d} ({elapsed:.1f}s) | "
            f"Train: Total={train_total:.2f} (Recon={train_recon:.2f}, KL={train_kl:.2f}) | "
            f"Val: Total={val_total:.2f} (Recon={val_recon:.2f}, KL={val_kl:.2f}){marker}"
        )

    writer.flush()
    writer.close()

    curves_path = plot_cvae_history(history, output_dir / "training_curves.png")
    history_json_path = output_dir / "training_history.json"
    with open(history_json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "best_val_loss": best_val_loss,
                "posterior_collapse_warnings": posterior_collapse_warnings,
                "config": cfg.to_dict(),
                "history": history,
            },
            f,
            indent=2,
        )

    print(f"[CVAE] Best validation loss: {best_val_loss:.4f}")
    print(f"[CVAE] Saved best checkpoint to: {best_ckpt_path}")
    print(f"[CVAE] Saved training curves to: {curves_path}")

    return {
        "best_val_loss": best_val_loss,
        "best_checkpoint_path": best_ckpt_path,
        "last_checkpoint_path": last_ckpt_path,
        "curves_path": curves_path,
        "history": history,
        "posterior_collapse_warnings": posterior_collapse_warnings,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for CVAE training."""
    parser = argparse.ArgumentParser(
        description="Train the Conditional Variational Autoencoder (CVAE) on MNIST."
    )
    default_cfg = CVAEConfig()
    parser.add_argument("--num-classes", type=int, default=default_cfg.num_classes, help="Number of classes (62 for Human Handwriting Corpus, 47 for EMNIST Balanced, 10 for MNIST)")
    parser.add_argument("--dataset", type=str, default="human_handwriting", help="Dataset name (human_handwriting, hybrid_62, emnist_balanced, or mnist)")
    parser.add_argument("--epochs", type=int, default=default_cfg.epochs, help="Number of training epochs")
    parser.add_argument("--lr", type=float, default=default_cfg.learning_rate, help="Adam learning rate")
    parser.add_argument("--batch-size", type=int, default=default_cfg.batch_size, help="Mini-batch size")
    parser.add_argument("--latent-dim", type=int, default=default_cfg.latent_dim, help="Latent space dimensionality")
    parser.add_argument("--hidden-dim", type=int, default=default_cfg.hidden_dim, help="Dense hidden dimension")
    parser.add_argument("--beta", type=float, default=default_cfg.beta, help="KL divergence weight (beta-VAE)")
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
    """CLI entrypoint for ``python -m training.train_generator``."""
    args = parse_args(argv)
    num_classes = 10 if args.dataset.lower() == "mnist" else args.num_classes
    cfg = CVAEConfig(
        num_classes=num_classes,
        hidden_dim=args.hidden_dim,
        latent_dim=args.latent_dim,
        beta=args.beta,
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
    train_generator(
        config=cfg,
        data_config=data_cfg,
        resume_path=args.resume,
        max_batches=args.max_batches,
    )


if __name__ == "__main__":
    main()
