"""Checkpoint management utilities for saving and resuming PyTorch models across devices."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.optim as optim


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: optim.Optimizer | None = None,
    epoch: int = 0,
    config: dict[str, Any] | None = None,
    metrics: dict[str, Any] | None = None,
    history: dict[str, list[float]] | None = None,
    model_type: str = "generic",
) -> Path:
    """Save a portable model checkpoint containing weights, optimizer state, and metadata.

    Weights are saved cleanly via ``state_dict()`` so checkpoints can be loaded
    seamlessly across CUDA, MPS, and CPU devices.

    Args:
        path: Destination file path for the ``.pt`` checkpoint.
        model: PyTorch module whose ``state_dict`` will be stored.
        optimizer: Optional optimizer whose state will be stored for resuming training.
        epoch: Last completed epoch index (1-based).
        config: Serializable configuration dictionary.
        metrics: Validation/training metrics at the time of saving.
        history: Epoch-by-epoch metric lists accumulated so far.
        model_type: Identifier string (e.g., 'classifier' or 'cvae').

    Returns:
        Resolved ``Path`` where the checkpoint was written.
    """
    target_path = Path(path)
    target_path.parent.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {
        "model_type": model_type,
        "epoch": int(epoch),
        "model_state_dict": model.state_dict(),
        "config": config or {},
        "metrics": metrics or {},
        "history": history or {},
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()

    torch.save(payload, target_path)
    return target_path


def load_checkpoint(
    path: str | Path,
    model: nn.Module | None = None,
    optimizer: optim.Optimizer | None = None,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Load a checkpoint safely onto the specified device.

    Args:
        path: Path to the saved ``.pt`` file.
        model: Optional model instance to populate with ``model_state_dict``.
        optimizer: Optional optimizer instance to populate with ``optimizer_state_dict``.
        device: Target device ('cpu', 'cuda', 'mps', or ``torch.device``).

    Returns:
        The loaded checkpoint dictionary.

    Raises:
        FileNotFoundError: If the checkpoint file does not exist.
        RuntimeError: If the checkpoint is corrupted or incompatible.
    """
    checkpoint_path = Path(path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found at '{checkpoint_path}'. "
            "Please train the model first or verify the checkpoint path."
        )

    target_device = torch.device(device) if isinstance(device, str) else device
    checkpoint: dict[str, Any] = torch.load(
        checkpoint_path,
        map_location=target_device,
        weights_only=False,
    )

    if model is not None:
        if "model_state_dict" not in checkpoint:
            raise RuntimeError(
                f"Checkpoint at '{checkpoint_path}' is missing 'model_state_dict'."
            )
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(target_device)

    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    return checkpoint
