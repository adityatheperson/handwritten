"""Complete Conditional Variational Autoencoder (CVAE) combining Encoder,
Reparameterization Trick, and Decoder.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from config import CVAEConfig
from models.decoder import CVAEDecoder
from models.encoder import CVAEEncoder, ensure_one_hot_labels


class ConditionalVAE(nn.Module):
    """Modular Conditional Variational Autoencoder for handwritten digit generation.

    Separates ``encoder`` and ``decoder`` into independent submodules so that
    inference-time generation requires only ``decoder``, a digit label, and a sampled
    latent vector ``z``.
    """

    def __init__(
        self,
        in_channels: int = 1,
        image_size: int = 28,
        num_classes: int = 10,
        conv1_channels: int = 32,
        conv2_channels: int = 64,
        hidden_dim: int = 256,
        latent_dim: int = 32,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.image_size = image_size
        self.num_classes = num_classes
        self.conv1_channels = conv1_channels
        self.conv2_channels = conv2_channels
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim

        self.encoder = CVAEEncoder(
            in_channels=in_channels,
            image_size=image_size,
            num_classes=num_classes,
            conv1_channels=conv1_channels,
            conv2_channels=conv2_channels,
            hidden_dim=hidden_dim,
            latent_dim=latent_dim,
        )
        self.decoder = CVAEDecoder(
            out_channels=in_channels,
            image_size=image_size,
            num_classes=num_classes,
            conv1_channels=conv1_channels,
            conv2_channels=conv2_channels,
            hidden_dim=hidden_dim,
            latent_dim=latent_dim,
        )

    @classmethod
    def from_config(cls, config: CVAEConfig | None = None) -> ConditionalVAE:
        """Instantiate ``ConditionalVAE`` from a ``CVAEConfig`` dataclass."""
        cfg = config or CVAEConfig()
        return cls(
            in_channels=cfg.in_channels,
            image_size=cfg.image_size,
            num_classes=cfg.num_classes,
            conv1_channels=cfg.conv1_channels,
            conv2_channels=cfg.conv2_channels,
            hidden_dim=cfg.hidden_dim,
            latent_dim=cfg.latent_dim,
        )

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """Sample from N(mu, sigma^2) using the differentiable reparameterization trick.

        Mathematical formulation:
            std = exp(0.5 * logvar)
            epsilon ~ N(0, I)
            z = mu + epsilon * std

        Because randomness is isolated in the input-independent noise ``epsilon``,
        partial derivatives d(z)/d(mu) = 1 and d(z)/d(logvar) = 0.5 * epsilon * std
        are well-defined, enabling standard backpropagation through stochastic sampling.
        """
        std = torch.exp(0.5 * logvar)
        epsilon = torch.randn_like(std)
        z = mu + epsilon * std
        return z

    def encode(
        self,
        x: torch.Tensor,
        labels: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode input images and labels into latent Gaussian parameters ``(mu, logvar)``."""
        return self.encoder(x, labels)

    def decode(
        self,
        z: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        """Decode latent vectors and labels into reconstructed/generated images."""
        return self.decoder(z, labels)

    def forward(
        self,
        x: torch.Tensor,
        labels: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run a full forward pass through the CVAE: encode -> reparameterize -> decode.

        Args:
            x: Input image tensor of shape ``(B, 1, 28, 28)``.
            labels: Class indices ``(B,)`` or one-hot encoded labels ``(B, num_classes)``.

        Returns:
            Tuple ``(recon_x, mu, logvar)`` where:
            - ``recon_x``: Reconstructed images of shape ``(B, 1, 28, 28)``
            - ``mu``: Latent mean of shape ``(B, latent_dim)``
            - ``logvar``: Latent log-variance of shape ``(B, latent_dim)``
        """
        one_hot = ensure_one_hot_labels(
            labels, num_classes=self.num_classes, device=x.device, dtype=x.dtype
        )
        mu, logvar = self.encoder(x, one_hot)
        z = self.reparameterize(mu, logvar)
        recon_x = self.decoder(z, one_hot)
        return recon_x, mu, logvar
