"""Centralized configuration dataclasses for the bidirectional handwriting AI system.

All dataset, model architecture, training, and directory parameters are defined here
to avoid hardcoded magic numbers and allow seamless extension to larger character sets
(such as EMNIST) in future iterations.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent


@dataclass
class PathConfig:
    """Filesystem paths for datasets, model checkpoints, logs, and outputs."""

    root_dir: Path = PROJECT_ROOT
    datasets_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "datasets")
    checkpoints_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "checkpoints")
    outputs_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "outputs")
    logs_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "logs")

    def ensure_dirs(self) -> None:
        """Create required runtime directories if they do not exist."""
        for directory in (
            self.datasets_dir,
            self.checkpoints_dir,
            self.outputs_dir,
            self.logs_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


@dataclass
class DataConfig:
    """Dataset and image preprocessing parameters."""

    dataset_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "datasets")
    dataset_name: str = "human_handwriting"
    train_size: int = 49_600
    val_size: int = 6_200
    image_size: int = 28
    in_channels: int = 1
    num_classes: int = 62
    target_box_size: int = 20
    foreground_threshold: float = 0.08
    min_ink_fraction: float = 0.002
    min_bounding_span: int = 2
    num_workers: int = 0
    pin_memory: bool = False
    seed: int = 42


@dataclass
class ClassifierConfig:
    """Architecture and training hyperparameters for the CNN character/digit classifier."""

    in_channels: int = 1
    image_size: int = 28
    num_classes: int = 62
    conv1_channels: int = 32
    conv2_channels: int = 64
    kernel_size: int = 3
    padding: int = 1
    pool_size: int = 2
    hidden_dim: int = 256
    dropout: float = 0.3
    learning_rate: float = 0.001
    batch_size: int = 128
    epochs: int = 10
    seed: int = 42
    device: str = "auto"
    checkpoint_path: Path = field(
        default_factory=lambda: PROJECT_ROOT / "checkpoints" / "classifier_best.pt"
    )

    @property
    def flattened_size(self) -> int:
        """Compute spatial feature map size after two 2x2 max-pooling layers."""
        spatial = self.image_size // (self.pool_size * self.pool_size)
        return self.conv2_channels * spatial * spatial

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a JSON-compatible dictionary."""
        data = asdict(self)
        data["checkpoint_path"] = str(self.checkpoint_path)
        return data


@dataclass
class CVAEConfig:
    """Architecture and training hyperparameters for the Conditional VAE."""

    in_channels: int = 1
    image_size: int = 28
    num_classes: int = 62
    conv1_channels: int = 32
    conv2_channels: int = 64
    hidden_dim: int = 384
    latent_dim: int = 32
    beta: float = 0.85
    learning_rate: float = 0.001
    batch_size: int = 128
    epochs: int = 25
    seed: int = 42
    device: str = "auto"
    posterior_collapse_kl_threshold: float = 0.5
    checkpoint_path: Path = field(
        default_factory=lambda: PROJECT_ROOT / "checkpoints" / "cvae_best.pt"
    )

    @property
    def feature_map_size(self) -> int:
        """Spatial height/width after two stride-2 convolutions (28 -> 14 -> 7)."""
        return self.image_size // 4

    @property
    def flattened_size(self) -> int:
        """Total flattened convolutional features (64 * 7 * 7 = 3136 for 28x28)."""
        spatial = self.feature_map_size
        return self.conv2_channels * spatial * spatial

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a JSON-compatible dictionary."""
        data = asdict(self)
        data["checkpoint_path"] = str(self.checkpoint_path)
        return data


@dataclass
class AppConfig:
    """Top-level application configuration aggregating all sub-configs."""

    paths: PathConfig = field(default_factory=PathConfig)
    data: DataConfig = field(default_factory=DataConfig)
    classifier: ClassifierConfig = field(default_factory=ClassifierConfig)
    cvae: CVAEConfig = field(default_factory=CVAEConfig)
    seed: int = 42
    device: str = "auto"
