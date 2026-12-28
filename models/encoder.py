"""Conditional Variational Autoencoder (CVAE) Encoder module.

Default Architecture (Input: image B x 1 x 28 x 28, label B or B x 10):
1. Conv2d(1, 32, kernel_size=4, stride=2, padding=1) -> ReLU   [B x 32 x 14 x 14]
2. Conv2d(32, 64, kernel_size=4, stride=2, padding=1) -> ReLU  [B x 64 x 7 x 7]
3. Flatten                                                     [B x 3136]
4. Concatenate with one-hot label (B x 10)                     [B x 3146]
5. Linear(3136 + 10, 256) -> ReLU                              [B x 256]
6. Linear heads for mu (B x 32) and logvar (B x 32)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def ensure_one_hot_labels(
    labels: torch.Tensor,
    num_classes: int = 10,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Validate and convert class labels (1D indices or 2D one-hot vectors) to 2D float one-hot.

    Args:
        labels: Integer tensor of shape ``(B,)`` in ``[0, num_classes - 1]`` or
            already one-hot encoded tensor of shape ``(B, num_classes)``.
        num_classes: Number of distinct classes.
        device: Optional target device.
        dtype: Output floating-point dtype.

    Returns:
        One-hot tensor of shape ``(B, num_classes)``.

    Raises:
        ValueError: If labels have invalid rank, shape, or out-of-range class indices.
    """
    if labels.ndim == 2:
        if labels.shape[1] != num_classes:
            raise ValueError(
                f"Expected one-hot label width {num_classes}, got shape {tuple(labels.shape)}."
            )
        out = labels.to(dtype=dtype)
        return out.to(device) if device is not None else out

    if labels.ndim != 1:
        raise ValueError(
            f"Labels must be a 1D index tensor or 2D one-hot tensor, got shape {tuple(labels.shape)}."
        )

    if labels.numel() == 0:
        raise ValueError("Labels tensor cannot be empty.")

    if labels.is_floating_point() or labels.dtype == torch.bool:
        raise ValueError(f"1D class labels must be integer indices, got dtype {labels.dtype}.")

    min_lbl = int(labels.min().item())
    max_lbl = int(labels.max().item())
    if min_lbl < 0 or max_lbl >= num_classes:
        raise ValueError(
            f"Class labels must be in [0, {num_classes - 1}], got range [{min_lbl}, {max_lbl}]."
        )

    one_hot = F.one_hot(labels.long(), num_classes=num_classes).to(dtype=dtype)
    return one_hot.to(device) if device is not None else one_hot


class CVAEEncoder(nn.Module):
    """Convolutional encoder mapping ``(image, label)`` to latent Gaussian parameters ``(mu, logvar)``."""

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
        if image_size % 4 != 0:
            raise ValueError(
                f"image_size must be divisible by 4 for two stride-2 convolutions, got {image_size}."
            )

        self.in_channels = in_channels
        self.image_size = image_size
        self.num_classes = num_classes
        self.conv1_channels = conv1_channels
        self.conv2_channels = conv2_channels
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim

        self.feature_map_size = image_size // 4
        self.flattened_dim = conv2_channels * self.feature_map_size * self.feature_map_size

        self.conv1 = nn.Conv2d(
            in_channels, conv1_channels, kernel_size=4, stride=2, padding=1
        )
        self.relu1 = nn.ReLU()
        self.conv2 = nn.Conv2d(
            conv1_channels, conv2_channels, kernel_size=4, stride=2, padding=1
        )
        self.relu2 = nn.ReLU()
        self.flatten = nn.Flatten()

        self.fc_hidden = nn.Linear(self.flattened_dim + num_classes, hidden_dim)
        self.relu3 = nn.ReLU()

        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)

    def forward(
        self,
        x: torch.Tensor,
        labels: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode an image batch and corresponding class labels into ``(mu, logvar)``.

        Args:
            x: Image tensor of shape ``(B, C, H, W)``.
            labels: Class indices ``(B,)`` or one-hot encoded labels ``(B, num_classes)``.

        Returns:
            Tuple ``(mu, logvar)``, each of shape ``(B, latent_dim)``.
        """
        if x.ndim != 4:
            raise ValueError(f"Expected 4D image tensor (B, C, H, W), got shape {tuple(x.shape)}.")

        one_hot = ensure_one_hot_labels(
            labels, num_classes=self.num_classes, device=x.device, dtype=x.dtype
        )
        if one_hot.shape[0] != x.shape[0]:
            raise ValueError(
                f"Batch size mismatch between images ({x.shape[0]}) and labels ({one_hot.shape[0]})."
            )

        h = self.relu1(self.conv1(x))
        h = self.relu2(self.conv2(h))
        flat = self.flatten(h)

        conditioned = torch.cat([flat, one_hot], dim=1)
        hidden = self.relu3(self.fc_hidden(conditioned))

        mu = self.fc_mu(hidden)
        logvar = self.fc_logvar(hidden)
        return mu, logvar
