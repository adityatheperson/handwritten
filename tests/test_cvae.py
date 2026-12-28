"""Unit tests for the CVAE encoder, decoder, reparameterization trick, and label validation."""

from __future__ import annotations

import pytest
import torch

from config import CVAEConfig
from models.cvae import ConditionalVAE
from models.decoder import CVAEDecoder
from models.encoder import CVAEEncoder, ensure_one_hot_labels
from utils.seed import set_seed


def test_cvae_encoder_output_dimensions() -> None:
    """Verify CVAEEncoder produces mu and logvar tensors of shape (B, latent_dim)."""
    encoder = CVAEEncoder(latent_dim=32, num_classes=10)
    batch_size = 6
    x = torch.rand(batch_size, 1, 28, 28)
    labels = torch.tensor([0, 1, 2, 7, 8, 9], dtype=torch.long)

    mu, logvar = encoder(x, labels)
    assert mu.shape == (batch_size, 32)
    assert logvar.shape == (batch_size, 32)


def test_cvae_decoder_output_dimensions_and_bounds() -> None:
    """Verify CVAEDecoder maps (z, label) to (B, 1, 28, 28) images in [0, 1]."""
    decoder = CVAEDecoder(latent_dim=32, num_classes=10)
    batch_size = 5
    z = torch.randn(batch_size, 32)
    labels = torch.tensor([1, 3, 5, 7, 9], dtype=torch.long)

    out = decoder(z, labels)
    assert out.shape == (batch_size, 1, 28, 28)
    assert torch.all(out >= 0.0)
    assert torch.all(out <= 1.0)


def test_cvae_full_forward_pass() -> None:
    """Verify ConditionalVAE forward pass returns (recon_x, mu, logvar) with expected shapes."""
    cfg = CVAEConfig(latent_dim=16)
    cvae = ConditionalVAE.from_config(cfg)
    x = torch.rand(4, 1, 28, 28)
    labels = torch.tensor([2, 4, 6, 8], dtype=torch.long)

    recon_x, mu, logvar = cvae(x, labels)
    assert recon_x.shape == (4, 1, 28, 28)
    assert mu.shape == (4, 16)
    assert logvar.shape == (4, 16)


def test_reparameterization_trick_and_gradient_propagation() -> None:
    """Verify reparameterize(mu, logvar) follows z = mu + eps * exp(0.5 * logvar) and propagates gradients."""
    set_seed(123)
    mu = torch.randn(4, 32, requires_grad=True)
    logvar = torch.zeros(4, 32, requires_grad=True)

    z = ConditionalVAE.reparameterize(mu, logvar)
    assert z.shape == (4, 32)

    # When logvar is very negative (-100), std -> 0 and z should equal mu
    tiny_logvar = torch.full((4, 32), -100.0)
    z_deterministic = ConditionalVAE.reparameterize(mu, tiny_logvar)
    assert torch.allclose(z_deterministic, mu, atol=1e-6)

    # Verify gradients flow back to both mu and logvar
    objective = (z.pow(2)).sum()
    objective.backward()

    assert mu.grad is not None
    assert logvar.grad is not None
    assert torch.isfinite(mu.grad).all()
    assert torch.isfinite(logvar.grad).all()
    assert torch.any(mu.grad != 0.0)
    assert torch.any(logvar.grad != 0.0)


def test_label_validation_errors() -> None:
    """Verify ensure_one_hot_labels and encoder/decoder reject out-of-range or malformed labels."""
    with pytest.raises(ValueError, match="must be in \\[0, 9\\]"):
        ensure_one_hot_labels(torch.tensor([-1, 3]), num_classes=10)

    with pytest.raises(ValueError, match="must be in \\[0, 9\\]"):
        ensure_one_hot_labels(torch.tensor([2, 10]), num_classes=10)

    with pytest.raises(ValueError, match="integer indices"):
        ensure_one_hot_labels(torch.tensor([1.5, 2.0]), num_classes=10)

    encoder = CVAEEncoder()
    x = torch.rand(4, 1, 28, 28)
    mismatched_labels = torch.tensor([0, 1], dtype=torch.long)
    with pytest.raises(ValueError, match="Batch size mismatch"):
        encoder(x, mismatched_labels)
