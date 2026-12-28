"""Visualization utilities for dataset inspection, training curves, confusion matrices,
and generative model image grids.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageFilter


def sharpen_stroke_tensor(
    images: torch.Tensor,
    strength: float = 1.0,
    threshold: float = 0.40,
    gain: float = 9.0,
) -> torch.Tensor:
    """Smooth and sharpen CVAE decoder outputs using supersampled Gaussian level-set flow.

    Instead of sharpening directly on the coarse 28x28 grid (which accentuates blocky
    pixel staircases), this filter:
    1. Normalizes per-glyph peak intensity so faint strokes reach full ink density.
    2. Supersamples the continuous 28x28 probability field 4x (to 112x112) via bicubic
       interpolation.
    3. Applies a 2D Gaussian smoothing kernel at high resolution (equivalent to mean-curvature
       smoothing on the stroke boundary) to melt away pixel bumps into fluid pen curves.
    4. Applies a smooth sigmoid ink transfer curve at high resolution.
    5. Downsamples back to 28x28 with anti-aliased area averaging.

    Args:
        images: Tensor of shape ``(N, 1, H, W)`` or ``(1, H, W)`` with values in ``[0, 1]``.
        strength: Blend factor in ``[0.0, 1.5]`` between raw output (0.0) and smoothed ink (1.0).
        threshold: Level-set contour threshold in ``(0, 1)``.
        gain: Slope of the sigmoid ink transfer function.

    Returns:
        Smoothed and sharpened tensor of the same shape and device, bounded in ``[0.0, 1.0]``.
    """
    if strength <= 0.0:
        return torch.clamp(images, 0.0, 1.0)

    squeeze_back = False
    if images.ndim == 3:
        images = images.unsqueeze(1)
        squeeze_back = True

    x = torch.clamp(images, 0.0, 1.0)
    batch_size, _, h, w = x.shape

    # 1. Per-glyph peak normalization
    flat = x.view(batch_size, -1)
    peak = flat.max(dim=1, keepdim=True).values.view(batch_size, 1, 1, 1)
    x_norm = torch.where(peak > 0.15, torch.clamp(x / peak.clamp(min=1e-5), 0.0, 1.0), x)

    # 2. Bicubic supersampling (4x resolution) to reconstruct a continuous scalar field
    up_h, up_w = h * 4, w * 4
    x_up = F.interpolate(x_norm, size=(up_h, up_w), mode="bicubic", align_corners=False)
    x_up = torch.clamp(x_up, 0.0, 1.0)

    # 3. Separable 7x7 Gaussian contour smoothing (sigma ~ 1.45 at 4x resolution)
    #    This smooths jagged 28x28 grid corners into continuous, organic pen trajectories.
    coords = torch.arange(-3, 4, device=x.device, dtype=x.dtype)
    sigma = 1.45
    g1d = torch.exp(-(coords**2) / (2.0 * sigma * sigma))
    g1d = g1d / g1d.sum()
    g_h = g1d.view(1, 1, 7, 1)
    g_w = g1d.view(1, 1, 1, 7)

    smoothed = F.conv2d(F.pad(x_up, (0, 0, 3, 3), mode="replicate"), g_h)
    smoothed = F.conv2d(F.pad(smoothed, (3, 3, 0, 0), mode="replicate"), g_w)

    # Re-normalize peak after Gaussian smoothing so thin strokes remain solid
    s_peak = smoothed.view(batch_size, -1).max(dim=1, keepdim=True).values.view(batch_size, 1, 1, 1)
    smoothed = torch.where(
        s_peak > 0.12,
        torch.clamp(smoothed / s_peak.clamp(min=1e-5), 0.0, 1.0),
        smoothed,
    )

    # 4. Smooth sigmoid ink transfer curve at 4x resolution
    eff_gain = gain * min(1.3, max(0.5, float(strength)))
    low = torch.sigmoid(torch.tensor(-eff_gain * threshold, device=x.device, dtype=x.dtype))
    high = torch.sigmoid(
        torch.tensor(eff_gain * (1.0 - threshold), device=x.device, dtype=x.dtype)
    )
    curved = (torch.sigmoid(eff_gain * (smoothed - threshold)) - low) / (high - low + 1e-7)
    curved = torch.clamp(curved, 0.0, 1.0)

    # 5. Anti-aliased area downsampling back to native resolution
    down = F.interpolate(curved, size=(h, w), mode="area")

    blend = min(1.0, float(strength))
    out = torch.clamp((1.0 - blend) * x + blend * down, 0.0, 1.0)
    return out.squeeze(1) if squeeze_back else out


def upscale_and_sharpen_pil(
    img: Image.Image,
    target_size: tuple[int, int],
    threshold: float = 0.40,
    gain: float = 9.5,
) -> Image.Image:
    """Upscale a grayscale character PIL image into smooth, natural human-like pen strokes.

    Uses bicubic field interpolation followed by Gaussian curvature smoothing (to eliminate
    28x28 pixel grid stepping), a level-set sigmoid ink transfer curve, and a subtle
    anti-aliasing feather along the stroke edge.
    """
    gray = img.convert("L")
    target_w, target_h = target_size
    scale_factor = max(1.0, min(target_w / max(1, gray.width), target_h / max(1, gray.height)))

    # 1. Bicubic upscale to target resolution
    upscaled = gray.resize((target_w, target_h), Image.Resampling.BICUBIC)

    # 2. Gaussian contour smoothing proportional to the upscale factor
    #    Melts pixel corners into smooth, continuous curves
    blur_radius = max(0.6, 0.42 * scale_factor)
    smoothed = upscaled.filter(ImageFilter.GaussianBlur(radius=blur_radius))

    arr = np.asarray(smoothed, dtype=np.float32) / 255.0
    peak = float(arr.max())
    if peak > 0.12:
        arr = np.clip(arr / peak, 0.0, 1.0)

    # 3. Level-set sigmoid ink transfer curve
    low = 1.0 / (1.0 + math.exp(gain * threshold))
    high = 1.0 / (1.0 + math.exp(-gain * (1.0 - threshold)))
    curved = (1.0 / (1.0 + np.exp(-gain * (arr - threshold))) - low) / (high - low + 1e-7)
    uint8_arr = (np.clip(curved, 0.0, 1.0) * 255.0).round().astype(np.uint8)

    # 4. Subtle anti-aliasing pen-edge feather so stroke boundaries look natural
    crisp_pil = Image.fromarray(uint8_arr, mode="L")
    if scale_factor >= 2.0:
        crisp_pil = crisp_pil.filter(ImageFilter.GaussianBlur(radius=0.45))

    return crisp_pil


def tensor_to_pil(tensor: torch.Tensor | np.ndarray) -> Image.Image:
    """Convert a single 2D/3D tensor or array in [0, 1] into an 8-bit grayscale PIL Image.

    Args:
        tensor: Tensor or array of shape ``(H, W)``, ``(1, H, W)``, or ``(1, 1, H, W)``.

    Returns:
        Grayscale ('L') ``PIL.Image.Image``.
    """
    if isinstance(tensor, torch.Tensor):
        arr = tensor.detach().cpu().float().numpy()
    else:
        arr = np.asarray(tensor, dtype=np.float32)

    arr = np.squeeze(arr)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D grayscale image after squeezing, got shape {arr.shape}.")

    arr = np.clip(arr, 0.0, 1.0)
    uint8_arr = (arr * 255.0).round().astype(np.uint8)
    return Image.fromarray(uint8_arr, mode="L")


def make_image_grid(
    images: Sequence[Image.Image] | torch.Tensor | np.ndarray,
    nrow: int | None = None,
    padding: int = 2,
    pad_value: int = 40,
    scale: int = 1,
) -> Image.Image:
    """Assemble multiple grayscale images into a single grid ``PIL.Image``.

    Args:
        images: Sequence of PIL images, or batch tensor of shape ``(N, 1, H, W)`` / ``(N, H, W)``.
        nrow: Number of columns per row. Defaults to ``ceil(sqrt(N))``.
        padding: Pixel padding around each cell.
        pad_value: Grayscale intensity (0–255) for grid lines.
        scale: Optional nearest-neighbor integer upscale factor for crisp display.

    Returns:
        Combined grayscale ``PIL.Image.Image``.
    """
    pil_list: list[Image.Image] = []
    if isinstance(images, (torch.Tensor, np.ndarray)):
        batch = images.detach().cpu().numpy() if isinstance(images, torch.Tensor) else images
        if batch.ndim == 2:
            pil_list.append(tensor_to_pil(batch))
        else:
            for idx in range(batch.shape[0]):
                pil_list.append(tensor_to_pil(batch[idx]))
    else:
        pil_list = [img.convert("L") for img in images]

    if not pil_list:
        raise ValueError("Cannot create an image grid from an empty collection.")

    count = len(pil_list)
    cols = nrow if (nrow is not None and nrow > 0) else max(1, math.ceil(math.sqrt(count)))
    rows = math.ceil(count / cols)

    cell_w, cell_h = pil_list[0].size
    grid_w = cols * cell_w + (cols + 1) * padding
    grid_h = rows * cell_h + (rows + 1) * padding

    grid = Image.new("L", (grid_w, grid_h), color=int(np.clip(pad_value, 0, 255)))
    for idx, img in enumerate(pil_list):
        r = idx // cols
        c = idx % cols
        x = padding + c * (cell_w + padding)
        y = padding + r * (cell_h + padding)
        if img.size != (cell_w, cell_h):
            img = img.resize((cell_w, cell_h), Image.Resampling.BILINEAR)
        grid.paste(img, (x, y))

    if scale > 1:
        grid = upscale_and_sharpen_pil(grid, (grid_w * scale, grid_h * scale))

    return grid


def save_image_grid(
    images: Sequence[Image.Image] | torch.Tensor | np.ndarray,
    output_path: str | Path,
    nrow: int | None = None,
    padding: int = 2,
    pad_value: int = 40,
    scale: int = 1,
) -> Path:
    """Create and save an image grid as a PNG file."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    grid = make_image_grid(
        images=images,
        nrow=nrow,
        padding=padding,
        pad_value=pad_value,
        scale=scale,
    )
    grid.save(path, format="PNG")
    return path


def plot_dataset_samples(
    images: torch.Tensor,
    labels: torch.Tensor | Sequence[int],
    output_path: str | Path | None = None,
    nrow: int = 5,
    title: str = "MNIST Random Samples",
) -> Image.Image:
    """Visualize a grid of dataset samples with their ground-truth labels."""
    count = int(images.shape[0])
    cols = min(nrow, count)
    rows = math.ceil(count / cols)

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.8, rows * 2.0))
    axes_arr = np.atleast_1d(axes).flatten()

    for idx in range(len(axes_arr)):
        ax = axes_arr[idx]
        ax.axis("off")
        if idx < count:
            img_np = images[idx].detach().cpu().squeeze().numpy()
            lbl = int(labels[idx].item() if isinstance(labels, torch.Tensor) else labels[idx])
            ax.imshow(img_np, cmap="gray", vmin=0.0, vmax=1.0)
            ax.set_title(f"Label: {lbl}", fontsize=10)

    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout()

    if output_path is not None:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150, bbox_inches="tight")

    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba())
    pil_img = Image.fromarray(rgba).convert("RGB")
    plt.close(fig)
    return pil_img


def plot_classifier_history(
    history: dict[str, list[float]],
    output_path: str | Path,
) -> Path:
    """Plot and save training/validation loss and accuracy curves for the CNN classifier."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    epochs = range(1, len(history.get("train_loss", [])) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))

    ax1.plot(epochs, history.get("train_loss", []), marker="o", label="Train Loss")
    ax1.plot(epochs, history.get("val_loss", []), marker="s", label="Validation Loss")
    ax1.set_title("CNN Cross-Entropy Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend()

    train_acc_pct = [a * 100.0 for a in history.get("train_acc", [])]
    val_acc_pct = [a * 100.0 for a in history.get("val_acc", [])]
    ax2.plot(epochs, train_acc_pct, marker="o", label="Train Accuracy (%)")
    ax2.plot(epochs, val_acc_pct, marker="s", label="Validation Accuracy (%)")
    ax2.set_title("CNN Classification Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend()

    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_confusion_matrix(
    confusion_matrix: np.ndarray,
    output_path: str | Path,
    class_names: Sequence[str] | None = None,
) -> Path:
    """Render and save a labeled confusion matrix heatmap."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    num_classes = confusion_matrix.shape[0]
    labels = list(class_names) if class_names is not None else [str(i) for i in range(num_classes)]

    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(confusion_matrix, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set(
        xticks=np.arange(num_classes),
        yticks=np.arange(num_classes),
        xticklabels=labels,
        yticklabels=labels,
        title="CNN Test Confusion Matrix",
        ylabel="True Digit",
        xlabel="Predicted Digit",
    )

    thresh = confusion_matrix.max() / 2.0 if confusion_matrix.size > 0 else 0.0
    for i in range(num_classes):
        for j in range(num_classes):
            val = int(confusion_matrix[i, j])
            ax.text(
                j,
                i,
                f"{val}",
                ha="center",
                va="center",
                color="white" if val > thresh else "black",
                fontsize=9,
            )

    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_cvae_history(
    history: dict[str, list[float]],
    output_path: str | Path,
) -> Path:
    """Plot and save Reconstruction Loss, KL Divergence, and Total Loss curves for the CVAE."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    epochs = range(1, len(history.get("train_total_loss", [])) + 1)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))

    axes[0].plot(epochs, history.get("train_recon_loss", []), marker="o", label="Train Recon")
    axes[0].plot(epochs, history.get("val_recon_loss", []), marker="s", label="Val Recon")
    axes[0].set_title("Reconstruction Loss (BCE)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss (per sample)")
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend()

    axes[1].plot(epochs, history.get("train_kl_loss", []), marker="o", label="Train KL")
    axes[1].plot(epochs, history.get("val_kl_loss", []), marker="s", label="Val KL")
    axes[1].set_title("KL Divergence")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Nats (per sample)")
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend()

    axes[2].plot(epochs, history.get("train_total_loss", []), marker="o", label="Train Total")
    axes[2].plot(epochs, history.get("val_total_loss", []), marker="s", label="Val Total")
    axes[2].set_title("Total CVAE Loss (Recon + β·KL)")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Loss")
    axes[2].grid(True, linestyle="--", alpha=0.4)
    axes[2].legend()

    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_reconstructions(
    originals: torch.Tensor,
    reconstructions: torch.Tensor,
    labels: torch.Tensor | Sequence[int] | None,
    output_path: str | Path,
    max_items: int = 10,
) -> Path:
    """Save a two-row comparison of original input digits (top) vs CVAE reconstructions (bottom)."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    count = min(max_items, int(originals.shape[0]), int(reconstructions.shape[0]))
    fig, axes = plt.subplots(2, count, figsize=(count * 1.5, 3.4))

    for i in range(count):
        orig_np = originals[i].detach().cpu().squeeze().numpy()
        recon_np = reconstructions[i].detach().cpu().squeeze().numpy()

        ax_top = axes[0, i] if count > 1 else axes[0]
        ax_bot = axes[1, i] if count > 1 else axes[1]

        ax_top.imshow(orig_np, cmap="gray", vmin=0.0, vmax=1.0)
        ax_top.axis("off")
        if labels is not None:
            lbl = int(labels[i].item() if isinstance(labels, torch.Tensor) else labels[i])
            ax_top.set_title(f"Orig ({lbl})", fontsize=9)
        elif i == 0:
            ax_top.set_title("Original", fontsize=9)

        ax_bot.imshow(recon_np, cmap="gray", vmin=0.0, vmax=1.0)
        ax_bot.axis("off")
        ax_bot.set_title("Recon", fontsize=9)

    fig.suptitle("Original vs. CVAE Reconstructed Digits", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path
