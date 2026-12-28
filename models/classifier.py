"""Convolutional Neural Network (CNN) for handwritten digit classification.

Default Architecture (Input: B x 1 x 28 x 28):
1. Conv2d(1, 32, kernel_size=3, padding=1) -> ReLU -> MaxPool2d(2)   [B x 32 x 14 x 14]
2. Conv2d(32, 64, kernel_size=3, padding=1) -> ReLU -> MaxPool2d(2)  [B x 64 x 7 x 7]
3. Flatten                                                           [B x 3136]
4. Linear(3136, 128) -> ReLU -> Dropout(0.3)                         [B x 128]
5. Linear(128, 10)                                                   [B x 10] (raw logits)
"""

from __future__ import annotations

import torch
import torch.nn as nn

from config import ClassifierConfig


class DigitClassifierCNN(nn.Module):
    """Custom Convolutional Neural Network for handwritten character/digit classification.

    Returns unnormalized class logits from ``forward()`` for numerical stability with
    ``nn.CrossEntropyLoss``, and provides ``predict_proba()`` to obtain normalized
    ``Softmax`` probabilities during inference.
    """

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 10,
        image_size: int = 28,
        conv1_channels: int = 32,
        conv2_channels: int = 64,
        hidden_dim: int = 128,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        if image_size % 4 != 0:
            raise ValueError(
                f"image_size must be divisible by 4 for two 2x2 pooling layers, got {image_size}."
            )
        if num_classes < 2:
            raise ValueError(f"num_classes must be >= 2, got {num_classes}.")

        self.in_channels = in_channels
        self.num_classes = num_classes
        self.image_size = image_size
        self.conv1_channels = conv1_channels
        self.conv2_channels = conv2_channels
        self.hidden_dim = hidden_dim
        self.dropout_rate = dropout

        spatial_after_pool = image_size // 4
        self.flattened_dim = conv2_channels * spatial_after_pool * spatial_after_pool

        self.conv1 = nn.Conv2d(in_channels, conv1_channels, kernel_size=3, padding=1)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.conv2 = nn.Conv2d(conv1_channels, conv2_channels, kernel_size=3, padding=1)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(self.flattened_dim, hidden_dim)
        self.relu3 = nn.ReLU()
        self.dropout = nn.Dropout(p=dropout)
        self.fc2 = nn.Linear(hidden_dim, num_classes)

    @classmethod
    def from_config(cls, config: ClassifierConfig | None = None) -> DigitClassifierCNN:
        """Instantiate ``DigitClassifierCNN`` from a ``ClassifierConfig`` dataclass."""
        cfg = config or ClassifierConfig()
        return cls(
            in_channels=cfg.in_channels,
            num_classes=cfg.num_classes,
            image_size=cfg.image_size,
            conv1_channels=cfg.conv1_channels,
            conv2_channels=cfg.conv2_channels,
            hidden_dim=cfg.hidden_dim,
            dropout=cfg.dropout,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute raw class logits for a batch of input images.

        Args:
            x: Input image tensor of shape ``(B, C, H, W)``.

        Returns:
            Raw logit tensor of shape ``(B, num_classes)``.
        """
        if x.ndim != 4:
            raise ValueError(f"Expected 4D input tensor (B, C, H, W), got shape {tuple(x.shape)}.")

        h = self.pool1(self.relu1(self.conv1(x)))
        h = self.pool2(self.relu2(self.conv2(h)))
        h = self.flatten(h)
        h = self.dropout(self.relu3(self.fc1(h)))
        logits = self.fc2(h)
        return logits

    def extract_features(
        self,
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return intermediate convolutional feature maps ``(feat1, feat2)`` and final ``logits``.

        Used for perceptual feature-matching and semantic class-consistency guidance
        when training the Conditional VAE.
        """
        if x.ndim != 4:
            raise ValueError(f"Expected 4D input tensor (B, C, H, W), got shape {tuple(x.shape)}.")

        feat1 = self.relu1(self.conv1(x))
        p1 = self.pool1(feat1)
        feat2 = self.relu2(self.conv2(p1))
        p2 = self.pool2(feat2)
        flat = self.flatten(p2)
        hidden = self.relu3(self.fc1(flat))
        logits = self.fc2(hidden)
        return feat1, feat2, logits

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Compute softmax class probabilities for a batch of input images.

        Args:
            x: Input image tensor of shape ``(B, C, H, W)``.

        Returns:
            Probability tensor of shape ``(B, num_classes)`` summing to 1 along ``dim=-1``.
        """
        logits = self.forward(x)
        return torch.softmax(logits, dim=-1)
