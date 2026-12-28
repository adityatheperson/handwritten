"""Loss functions for training the Conditional Variational Autoencoder (CVAE).

Total Loss = Reconstruction Loss + beta * KL Divergence

- Reconstruction Loss: Binary Cross Entropy summed across all pixels (C * H * W)
  and averaged over the mini-batch (B).
- KL Divergence: Analytical Kullback-Leibler divergence between N(mu, diag(sigma^2))
  and the standard normal prior N(0, I), summed across latent dimensions and
  averaged over the mini-batch:
      KL = -0.5 * sum(1 + logvar - mu^2 - exp(logvar))
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class CVAELossOutput:
    """Decomposed CVAE objective components for optimization and independent logging."""

    total_loss: torch.Tensor
    recon_loss: torch.Tensor
    kl_loss: torch.Tensor
    beta: float
    perceptual_loss: torch.Tensor | None = None
    class_loss: torch.Tensor | None = None


def compute_reconstruction_loss(
    recon_x: torch.Tensor,
    target_x: torch.Tensor,
) -> torch.Tensor:
    """Compute Binary Cross-Entropy reconstruction loss summed over pixels and averaged over batch.

    Args:
        recon_x: Reconstructed image tensor in ``[0, 1]`` of shape ``(B, C, H, W)``.
        target_x: Original image tensor in ``[0, 1]`` of shape ``(B, C, H, W)``.

    Returns:
        Scalar tensor representing average per-sample pixel-summed BCE loss.
    """
    if recon_x.shape != target_x.shape:
        raise ValueError(
            f"Shape mismatch between recon_x {tuple(recon_x.shape)} and target_x {tuple(target_x.shape)}."
        )
    batch_size = recon_x.shape[0]
    if batch_size == 0:
        raise ValueError("Batch size must be positive.")

    # Clamp slightly inside [1e-7, 1 - 1e-7] for numerical safety while preserving exact BCE semantics
    recon_clamped = torch.clamp(recon_x, min=1e-7, max=1.0 - 1e-7)
    target_clamped = torch.clamp(target_x, min=0.0, max=1.0)

    bce_per_pixel = F.binary_cross_entropy(recon_clamped, target_clamped, reduction="none")
    bce_per_sample = bce_per_pixel.view(batch_size, -1).sum(dim=1)
    return bce_per_sample.mean()


def compute_kl_divergence(
    mu: torch.Tensor,
    logvar: torch.Tensor,
) -> torch.Tensor:
    """Compute analytical KL divergence summed over latent dimensions and averaged over batch.

    Formula per sample:
        KL = -0.5 * sum_{d=1}^{D} (1 + logvar_d - mu_d^2 - exp(logvar_d))

    Args:
        mu: Latent mean tensor of shape ``(B, D)``.
        logvar: Latent log-variance tensor of shape ``(B, D)``.

    Returns:
        Scalar tensor representing average per-sample KL divergence (in nats).
    """
    if mu.shape != logvar.shape:
        raise ValueError(
            f"Shape mismatch between mu {tuple(mu.shape)} and logvar {tuple(logvar.shape)}."
        )
    if mu.ndim != 2:
        raise ValueError(f"Expected 2D latent tensors (B, D), got shape {tuple(mu.shape)}.")

    kl_per_dim = -0.5 * (1.0 + logvar - mu.pow(2) - torch.exp(logvar))
    kl_per_sample = kl_per_dim.sum(dim=1)
    return kl_per_sample.mean()


def cvae_loss_function(
    recon_x: torch.Tensor,
    target_x: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    beta: float = 1.0,
    perceptual_loss: torch.Tensor | None = None,
    class_loss: torch.Tensor | None = None,
    perceptual_weight: float = 0.0,
    class_weight: float = 0.0,
) -> CVAELossOutput:
    """Calculate the full beta-CVAE objective and return separated loss components.

    Total Loss = Reconstruction Loss + beta * KL Divergence
                 + perceptual_weight * Perceptual Loss + class_weight * Class-Consistency Loss

    Args:
        recon_x: Reconstructed images ``(B, 1, 28, 28)``.
        target_x: Ground-truth images ``(B, 1, 28, 28)``.
        mu: Latent distribution mean ``(B, latent_dim)``.
        logvar: Latent distribution log-variance ``(B, latent_dim)``.
        beta: Weighting coefficient on the KL divergence term (default: 1.0).
        perceptual_loss: Optional frozen-CNN feature-matching loss tensor.
        class_loss: Optional frozen-CNN cross-entropy class-consistency loss tensor.
        perceptual_weight: Multiplier on ``perceptual_loss``.
        class_weight: Multiplier on ``class_loss``.

    Returns:
        ``CVAELossOutput`` with ``total_loss``, ``recon_loss``, ``kl_loss``, and ``beta``.
    """
    if beta < 0.0:
        raise ValueError(f"beta must be non-negative, got {beta}.")

    recon_loss = compute_reconstruction_loss(recon_x, target_x)
    kl_loss = compute_kl_divergence(mu, logvar)
    total_loss = recon_loss + beta * kl_loss

    if perceptual_loss is not None and perceptual_weight > 0.0:
        total_loss = total_loss + perceptual_weight * perceptual_loss
    if class_loss is not None and class_weight > 0.0:
        total_loss = total_loss + class_weight * class_loss

    return CVAELossOutput(
        total_loss=total_loss,
        recon_loss=recon_loss,
        kl_loss=kl_loss,
        beta=float(beta),
        perceptual_loss=perceptual_loss,
        class_loss=class_loss,
    )
