"""Reproducible random seed utilities across Python, NumPy, and PyTorch."""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def set_seed(seed: int = 42, deterministic: bool = True) -> int:
    """Seed Python, NumPy, and PyTorch (CPU, CUDA, MPS) random number generators.

    Args:
        seed: Non-negative integer seed value.
        deterministic: Whether to configure deterministic cuDNN behavior when available.

    Returns:
        The applied integer seed.

    Raises:
        ValueError: If ``seed`` is not an integer or is negative.
    """
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError(f"Seed must be a non-negative integer, got {seed!r}.")

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    if hasattr(torch, "mps") and hasattr(torch.mps, "manual_seed"):
        try:
            torch.mps.manual_seed(seed)
        except Exception:
            pass

    if deterministic and hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    return seed


def make_torch_generator(
    seed: int | None = None,
    device: torch.device | str = "cpu",
) -> torch.Generator:
    """Create a seeded ``torch.Generator`` on CPU for cross-device reproducibility.

    Sampling on CPU with a seeded generator and moving tensors to the target device
    guarantees identical random draws across CUDA, MPS, and CPU backends.
    """
    gen = torch.Generator(device="cpu")
    if seed is not None:
        if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
            raise ValueError(f"Seed must be a non-negative integer, got {seed!r}.")
        gen.manual_seed(seed)
    else:
        gen.seed()
    return gen
