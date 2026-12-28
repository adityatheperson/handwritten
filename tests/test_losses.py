"""Unit tests for the CVAE reconstruction, KL divergence, and beta-weighted total loss."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from training.losses import (
    compute_kl_divergence,
    compute_reconstruction_loss,
    cvae_loss_function,
)


def test_kl_divergence_zero_at_standard_normal_prior() -> None:
    """When mu = 0 and logvar = 0 (sigma = 1), KL divergence to N(0, I) must be exactly 0."""
    mu = torch.zeros(6, 32)
    logvar = torch.zeros(6, 32)
    kl = compute_kl_divergence(mu, logvar)
    assert torch.isclose(kl, torch.tensor(0.0), atol=1e-7)


def test_kl_divergence_analytical_formula() -> None:
    """Verify compute_kl_divergence matches -0.5 * sum(1 + logvar - mu^2 - exp(logvar)) averaged over batch."""
    mu = torch.tensor([[1.0, -2.0], [0.5, 0.0]], dtype=torch.float32)
    logvar = torch.tensor([[0.0, 0.5], [-0.5, 0.2]], dtype=torch.float32)

    expected_per_sample = -0.5 * torch.sum(1.0 + logvar - mu.pow(2) - torch.exp(logvar), dim=1)
    expected_kl = expected_per_sample.mean()

    actual_kl = compute_kl_divergence(mu, logvar)
    assert torch.isclose(actual_kl, expected_kl, atol=1e-6)
    assert float(actual_kl.item()) > 0.0


def test_reconstruction_loss_pixel_sum_batch_mean() -> None:
    """Verify reconstruction loss sums BCE across pixels and averages across the batch."""
    batch_size = 4
    recon_x = torch.full((batch_size, 1, 28, 28), 0.7, dtype=torch.float32)
    target_x = torch.ones((batch_size, 1, 28, 28), dtype=torch.float32)

    expected = F.binary_cross_entropy(recon_x, target_x, reduction="sum") / batch_size
    actual = compute_reconstruction_loss(recon_x, target_x)

    assert torch.isclose(actual, expected, atol=1e-4)


def test_cvae_loss_function_components_and_beta_scaling() -> None:
    """Verify cvae_loss_function returns separated components and scales KL by beta."""
    recon_x = torch.rand(5, 1, 28, 28).clamp(0.05, 0.95)
    target_x = (torch.rand(5, 1, 28, 28) > 0.5).float()
    mu = torch.randn(5, 16)
    logvar = torch.randn(5, 16) * 0.2

    out_b1 = cvae_loss_function(recon_x, target_x, mu, logvar, beta=1.0)
    out_b25 = cvae_loss_function(recon_x, target_x, mu, logvar, beta=2.5)
    out_b0 = cvae_loss_function(recon_x, target_x, mu, logvar, beta=0.0)

    assert torch.isclose(out_b1.total_loss, out_b1.recon_loss + out_b1.kl_loss, atol=1e-5)
    assert torch.isclose(
        out_b25.total_loss, out_b25.recon_loss + 2.5 * out_b25.kl_loss, atol=1e-5
    )
    assert torch.isclose(out_b0.total_loss, out_b0.recon_loss, atol=1e-6)


def test_cvae_loss_rejects_negative_beta() -> None:
    """Verify negative beta values raise a ValueError."""
    x = torch.full((2, 1, 28, 28), 0.5)
    mu = torch.zeros(2, 8)
    logvar = torch.zeros(2, 8)
    with pytest.raises(ValueError, match="beta must be non-negative"):
        cvae_loss_function(x, x, mu, logvar, beta=-0.5)
