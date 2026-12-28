"""Device detection and selection utilities.

Prioritizes hardware acceleration in the order:
1. NVIDIA CUDA
2. Apple Silicon Metal Performance Shaders (MPS)
3. CPU
"""

from __future__ import annotations

import torch


def get_device(preferred: str | torch.device | None = "auto") -> torch.device:
    """Detect and return the highest-priority available compute device.

    Args:
        preferred: Optional override ('auto', 'cuda', 'mps', 'cpu', or a torch.device).

    Returns:
        A valid ``torch.device`` instance.

    Raises:
        ValueError: If an explicitly requested device is unsupported or unavailable.
    """
    if isinstance(preferred, torch.device):
        return preferred

    normalized = (preferred or "auto").strip().lower()

    if normalized == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    if normalized.startswith("cuda"):
        if not torch.cuda.is_available():
            raise ValueError("CUDA was requested, but torch.cuda.is_available() is False.")
        return torch.device(normalized)

    if normalized == "mps":
        if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            raise ValueError("MPS was requested, but Apple Silicon MPS is unavailable.")
        return torch.device("mps")

    if normalized == "cpu":
        return torch.device("cpu")

    raise ValueError(
        f"Unrecognized device '{preferred}'. Choose from 'auto', 'cuda', 'mps', or 'cpu'."
    )


def get_device_description(device: torch.device | None = None) -> str:
    """Return a human-readable description of the active compute device."""
    resolved = device or get_device("auto")
    if resolved.type == "cuda":
        idx = resolved.index or 0
        name = torch.cuda.get_device_name(idx)
        return f"CUDA ({name})"
    if resolved.type == "mps":
        return "Apple Silicon MPS"
    return "CPU"
