"""Conditional Variational Autoencoder (CVAE) Decoder module.

Default Architecture (Input: latent z B x 32, one-hot label B x 10):
1. Concatenate z and one-hot label                                  [B x 42]
2. Linear(32 + 10, 256) -> ReLU                                     [B x 256]
3. Linear(256, 64 * 7 * 7) -> ReLU                                  [B x 3136]
4. Reshape to (B, 64, 7, 7)                                         [B x 64 x 7 x 7]
5. ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1) -> ReLU  [B x 32 x 14 x 14]
6. ConvTranspose2d(32, 1, kernel_size=4, stride=2, padding=1) -> Sigmoid [B x 1 x 28 x 28]
"""

from __future__ import annotations

import torch
import torch.nn as nn

from models.encoder import ensure_one_hot_labels


class CVAEDecoder(nn.Module):
    """Convolutional decoder mapping ``(z, label)`` to a reconstructed ``1x28x28`` image."""

    def __init__(
        self,
        out_channels: int = 1,
        image_size: int = 28,
        num_classes: int = 10,
        conv1_channels: int = 32,
        conv2_channels: int = 64,
        hidden_dim: int = 256,
        latent_dim: int = 32,
    ) -> None:
        super().__init__()
        if image_size % 4 != 0:
            raise ValueError(
                f"image_size must be divisible by 4 for two stride-2 transposed convolutions, got {image_size}."
            )

        self.out_channels = out_channels
        self.image_size = image_size
        self.num_classes = num_classes
        self.conv1_channels = conv1_channels
        self.conv2_channels = conv2_channels
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim

        self.feature_map_size = image_size // 4
        self.flattened_dim = conv2_channels * self.feature_map_size * self.feature_map_size

        self.fc1 = nn.Linear(latent_dim + num_classes, hidden_dim)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, self.flattened_dim)
        self.relu2 = nn.ReLU()

        self.deconv1 = nn.ConvTranspose2d(
            conv2_channels, conv1_channels, kernel_size=4, stride=2, padding=1
        )
        self.relu3 = nn.ReLU()
        self.deconv2 = nn.ConvTranspose2d(
            conv1_channels, out_channels, kernel_size=4, stride=2, padding=1
        )
        self.sigmoid = nn.Sigmoid()

    def forward(
        self,
        z: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        """Decode latent vectors and class labels into normalized ``[0, 1]`` images.

        Args:
            z: Latent vectors of shape ``(B, latent_dim)``.
            labels: Class indices ``(B,)`` or one-hot encoded labels ``(B, num_classes)``.

        Returns:
            Generated image tensor of shape ``(B, out_channels, image_size, image_size)``
            with pixel intensities in ``[0, 1]``.
        """
        if z.ndim != 2 or z.shape[1] != self.latent_dim:
            raise ValueError(
                f"Expected latent tensor of shape (B, {self.latent_dim}), got {tuple(z.shape)}."
            )

        one_hot = ensure_one_hot_labels(
            labels, num_classes=self.num_classes, device=z.device, dtype=z.dtype
        )
        if one_hot.shape[0] != z.shape[0]:
            raise ValueError(
                f"Batch size mismatch between latent vectors ({z.shape[0]}) and labels ({one_hot.shape[0]})."
            )

        conditioned = torch.cat([z, one_hot], dim=1)
        h = self.relu1(self.fc1(conditioned))
        h = self.relu2(self.fc2(h))

        h = h.view(
            -1,
            self.conv2_channels,
            self.feature_map_size,
            self.feature_map_size,
        )
        h = self.relu3(self.deconv1(h))
        out = self.sigmoid(self.deconv2(h))
        return out
