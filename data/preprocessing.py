"""Image preprocessing pipeline for handwritten digit inputs.

Transforms user-drawn sketches or uploaded photos into the canonical MNIST format:
- Grayscale [0.0, 1.0] intensity with white ink on a black background
- Aspect-ratio-preserving resize into a 20x20 bounding box
- Center-of-mass alignment inside a 28x28 canvas
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torchvision import transforms


@dataclass
class PreprocessedImage:
    """Container holding both the model-ready tensor and human-viewable images."""

    tensor: torch.Tensor  # Shape: (1, 1, 28, 28), float32 in [0.0, 1.0]
    pil_image: Image.Image  # Shape: 28x28 grayscale ('L') PIL image
    original_pil: Image.Image  # Extracted raw input image as PIL
    inverted: bool  # Whether background polarity inversion was applied
    bounding_box: tuple[int, int, int, int]  # (row_min, col_min, row_max, col_max)


def get_mnist_transform() -> transforms.Compose:
    """Return the canonical torchvision transform mapping PIL images to [0, 1] tensors."""
    return transforms.Compose([transforms.ToTensor()])


def _transpose_emnist_tensor(tensor: torch.Tensor) -> torch.Tensor:
    """Transpose EMNIST tensors from stored (1, W, H) layout to upright (1, H, W)."""
    return tensor.transpose(-2, -1).contiguous()


def get_emnist_transform() -> transforms.Compose:
    """Return the torchvision transform for EMNIST that normalizes to [0, 1] and fixes orientation."""
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Lambda(_transpose_emnist_tensor),
        ]
    )


def _extract_pil_image(image_input: Any) -> Image.Image:
    """Convert diverse input representations (PIL, NumPy, Tensor, path, Gradio dict) to PIL."""
    if image_input is None:
        raise ValueError("No image provided. Please draw or upload a digit image.")

    if isinstance(image_input, dict):
        # Gradio 4+/5+/6+ Sketchpad / ImageEditor dictionary format:
        # Check composite first, then layers, then background, picking the first non-blank image.
        candidates: list[Image.Image] = []
        composite = image_input.get("composite")
        if composite is not None:
            candidates.append(_extract_pil_image(composite))

        layers = image_input.get("layers")
        if layers and len(layers) > 0:
            layer_imgs = [_extract_pil_image(layer) for layer in layers if layer is not None]
            if layer_imgs:
                merged = layer_imgs[0].convert("RGBA")
                for extra_layer in layer_imgs[1:]:
                    merged = Image.alpha_composite(merged, extra_layer.convert("RGBA"))
                candidates.append(merged)

        background = image_input.get("background")
        if background is not None:
            candidates.append(_extract_pil_image(background))

        if not candidates:
            raise ValueError("Received an empty drawing canvas. Please draw a digit first.")

        for candidate in candidates:
            gray_check = _to_grayscale_handling_transparency(candidate)
            if float(gray_check.max() - gray_check.min()) >= 0.03:
                return candidate
        return candidates[0]

    if isinstance(image_input, (str, Path)):
        path = Path(image_input)
        if not path.is_file():
            raise ValueError(f"Image file does not exist: '{path}'.")
        return Image.open(path).copy()

    if isinstance(image_input, Image.Image):
        return image_input.copy()

    if isinstance(image_input, torch.Tensor):
        arr = image_input.detach().cpu().numpy()
        return _numpy_to_pil(arr)

    if isinstance(image_input, np.ndarray):
        return _numpy_to_pil(image_input)

    raise ValueError(f"Unsupported image input type: {type(image_input).__name__}.")


def _numpy_to_pil(arr: np.ndarray) -> Image.Image:
    """Convert a NumPy array of arbitrary channel layout and dtype into a PIL Image."""
    if arr.size == 0:
        raise ValueError("Input image array is empty.")

    arr = np.asarray(arr)
    while arr.ndim > 3 and arr.shape[0] == 1:
        arr = arr[0]

    if arr.ndim == 3 and arr.shape[0] in (1, 3, 4) and arr.shape[2] not in (1, 3, 4):
        # Convert CHW -> HWC
        arr = np.transpose(arr, (1, 2, 0))

    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[:, :, 0]

    if arr.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D image array, got shape {arr.shape}.")

    if np.issubdtype(arr.dtype, np.floating):
        if np.isnan(arr).any() or np.isinf(arr).any():
            raise ValueError("Input image contains NaN or Inf values.")
        max_val = float(arr.max())
        min_val = float(arr.min())
        if min_val < 0.0 or max_val > 1.0:
            if max_val <= 255.0 and min_val >= 0.0:
                arr = np.clip(arr, 0.0, 255.0).round().astype(np.uint8)
            else:
                raise ValueError(
                    f"Floating-point image values out of expected range: [{min_val}, {max_val}]."
                )
        else:
            arr = (np.clip(arr, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    else:
        arr = np.clip(arr, 0, 255).astype(np.uint8)

    return Image.fromarray(arr)


def _to_grayscale_handling_transparency(pil_img: Image.Image) -> np.ndarray:
    """Convert a PIL image to a 2D float32 array in [0, 1], resolving alpha transparency.

    Handles three common RGBA/LA conventions:
    1. Fully opaque RGBA image (alpha == 1.0 everywhere): returns standard RGB luminance.
    2. Partially transparent image (e.g. strokes drawn on a transparent canvas where
       alpha > 0 only on the stroke): composites strokes over an opaque contrasting
       background (white background for dark strokes, black background for bright strokes).
    3. Fully transparent image (alpha == 0.0 everywhere): returns a zero array.
    """
    if pil_img.mode in ("RGBA", "LA") or (
        pil_img.mode == "P" and "transparency" in pil_img.info
    ):
        rgba = pil_img.convert("RGBA")
        rgba_arr = np.asarray(rgba, dtype=np.float32) / 255.0
        rgb = rgba_arr[:, :, :3]
        alpha = rgba_arr[:, :, 3]

        # Standard luminance from RGB
        luma = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]

        alpha_max = float(alpha.max())
        alpha_min = float(alpha.min())

        if alpha_max <= 1e-3:
            # Completely transparent empty canvas
            return np.zeros_like(alpha, dtype=np.float32)

        if alpha_min >= 0.99:
            # Fully opaque RGBA image: all visual content resides in the RGB luminance
            return np.clip(luma, 0.0, 1.0)

        # Partially transparent image: composite foreground strokes against a contrasting background
        opaque_mask = alpha > 0.05
        if opaque_mask.any():
            mean_stroke_luma = float(luma[opaque_mask].mean())
            bg_color = 1.0 if mean_stroke_luma < 0.5 else 0.0
            composited = luma * alpha + bg_color * (1.0 - alpha)
            return np.clip(composited, 0.0, 1.0)

        return np.clip(luma, 0.0, 1.0)

    gray_pil = pil_img.convert("L")
    return np.asarray(gray_pil, dtype=np.float32) / 255.0


def _correct_background_polarity(gray: np.ndarray) -> tuple[np.ndarray, bool]:
    """Ensure foreground strokes are bright (near 1.0) and background is dark (near 0.0).

    Inspects the image border pixels (and falls back to global median) to estimate
    the background intensity. If the background is bright (> 0.5), inverts the image.
    """
    h, w = gray.shape
    if h >= 4 and w >= 4:
        top = gray[0, :]
        bottom = gray[-1, :]
        left = gray[1:-1, 0]
        right = gray[1:-1, -1]
        border = np.concatenate([top, bottom, left, right])
        bg_estimate = float(np.median(border))
    else:
        bg_estimate = float(np.median(gray))

    inverted = False
    if bg_estimate > 0.5:
        gray = 1.0 - gray
        inverted = True
        bg_estimate = 1.0 - bg_estimate

    # Subtract residual background floor (e.g. off-white paper noise) and rescale to [0, 1]
    if bg_estimate > 0.02:
        gray = np.clip(gray - bg_estimate, 0.0, 1.0)
    peak = float(gray.max())
    if peak > 1e-5:
        gray = gray / peak

    return gray, inverted


def _compute_center_of_mass(canvas: np.ndarray) -> tuple[float, float]:
    """Compute the intensity-weighted center of mass (row_com, col_com) of a 2D array."""
    total_mass = float(canvas.sum())
    h, w = canvas.shape
    if total_mass <= 1e-8:
        return (h - 1) / 2.0, (w - 1) / 2.0

    rows = np.arange(h, dtype=np.float32)[:, None]
    cols = np.arange(w, dtype=np.float32)[None, :]
    row_com = float((canvas * rows).sum() / total_mass)
    col_com = float((canvas * cols).sum() / total_mass)
    return row_com, col_com


def _shift_by_center_of_mass(
    box_img: np.ndarray,
    canvas_size: int = 28,
) -> np.ndarray:
    """Place a cropped/resized digit onto a ``canvas_size x canvas_size`` canvas
    aligned by its center of mass, clamping shifts so no foreground pixels are clipped.
    """
    bh, bw = box_img.shape
    canvas = np.zeros((canvas_size, canvas_size), dtype=np.float32)

    # Initial geometric centering
    top = (canvas_size - bh) // 2
    left = (canvas_size - bw) // 2
    canvas[top : top + bh, left : left + bw] = box_img

    # Compute center of mass on the canvas and desired target center
    row_com, col_com = _compute_center_of_mass(canvas)
    target_center = (canvas_size - 1) / 2.0

    shift_r = int(round(target_center - row_com))
    shift_c = int(round(target_center - col_com))

    # Clamp the placement offsets so the bounding box stays inside the canvas with a clean border
    min_pad_r = 2 if (canvas_size - bh) >= 4 else 0
    min_pad_c = 2 if (canvas_size - bw) >= 4 else 0
    final_top = int(np.clip(top + shift_r, min_pad_r, canvas_size - bh - min_pad_r))
    final_left = int(np.clip(left + shift_c, min_pad_c, canvas_size - bw - min_pad_c))

    centered = np.zeros((canvas_size, canvas_size), dtype=np.float32)
    centered[final_top : final_top + bh, final_left : final_left + bw] = box_img
    return centered


def preprocess_digit_image(
    image_input: Any,
    canvas_size: int = 28,
    target_box_size: int = 20,
    foreground_threshold: float = 0.08,
    min_ink_fraction: float = 0.001,
) -> PreprocessedImage:
    """Preprocess a user-drawn or uploaded digit image into a normalized 28x28 MNIST tensor.

    Steps:
    1. Extract image and convert to grayscale while handling transparent backgrounds.
    2. Detect and correct background polarity so strokes are white (1.0) on black (0.0).
    3. Validate that the image is neither blank nor uniform noise.
    4. Crop whitespace around the foreground bounding box.
    5. Preserve aspect ratio while resizing the digit to fit inside a 20x20 box.
    6. Center the digit on a 28x28 canvas using its center of mass.
    7. Normalize intensities to [0, 1] and package into a ``(1, 1, 28, 28)`` tensor.

    Args:
        image_input: PIL Image, NumPy array, PyTorch Tensor, file path, or Gradio dict.
        canvas_size: Final square image dimension (default: 28).
        target_box_size: Maximum inner bounding box dimension (default: 20).
        foreground_threshold: Minimum normalized pixel value considered part of a stroke.
        min_ink_fraction: Minimum fraction of active foreground pixels required.

    Returns:
        A ``PreprocessedImage`` with ``tensor`` of shape ``(1, 1, 28, 28)`` and ``pil_image``.

    Raises:
        ValueError: If the input is None, malformed, or blank.
    """
    pil_raw = _extract_pil_image(image_input)
    if pil_raw.width < 2 or pil_raw.height < 2:
        raise ValueError(
            f"Image dimensions ({pil_raw.width}x{pil_raw.height}) are too small to process."
        )

    gray = _to_grayscale_handling_transparency(pil_raw)

    # Check if the raw image has virtually zero variance (completely uniform / blank)
    if float(gray.max() - gray.min()) < 0.03:
        raise ValueError(
            "Input image appears to be blank. Please draw or upload a clear digit."
        )

    gray, inverted = _correct_background_polarity(gray)

    # Threshold out faint background artifacts
    cleaned = np.where(gray >= foreground_threshold, gray, 0.0)
    fg_mask = cleaned > 0.0
    fg_count = int(fg_mask.sum())
    total_pixels = int(cleaned.size)

    if fg_count == 0 or (fg_count / max(1, total_pixels)) < min_ink_fraction:
        raise ValueError(
            "Input image is blank or contains insufficient ink to recognize a digit."
        )

    # Find bounding box of foreground pixels
    rows, cols = np.where(fg_mask)
    r_min, r_max = int(rows.min()), int(rows.max())
    c_min, c_max = int(cols.min()), int(cols.max())

    cropped = cleaned[r_min : r_max + 1, c_min : c_max + 1]
    crop_h, crop_w = cropped.shape

    # Aspect-ratio-preserving resize so max(height, width) == target_box_size (20)
    scale = float(target_box_size) / float(max(crop_h, crop_w))
    new_h = max(1, min(target_box_size, int(round(crop_h * scale))))
    new_w = max(1, min(target_box_size, int(round(crop_w * scale))))

    cropped_uint8 = (np.clip(cropped, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    resized_pil = Image.fromarray(cropped_uint8, mode="L").resize(
        (new_w, new_h),
        Image.Resampling.BILINEAR,
    )
    resized_arr = np.asarray(resized_pil, dtype=np.float32) / 255.0

    # Re-normalize peak intensity after downsampling so thin strokes remain crisp
    max_intensity = float(resized_arr.max())
    if max_intensity > 1e-5:
        resized_arr = np.clip(resized_arr / max_intensity, 0.0, 1.0)

    # Center on 28x28 canvas by center of mass
    centered = _shift_by_center_of_mass(resized_arr, canvas_size=canvas_size)
    centered = np.clip(centered, 0.0, 1.0)

    processed_pil = Image.fromarray(
        (centered * 255.0).round().astype(np.uint8),
        mode="L",
    )
    tensor = torch.from_numpy(centered).float().unsqueeze(0).unsqueeze(0)

    return PreprocessedImage(
        tensor=tensor,
        pil_image=processed_pil,
        original_pil=pil_raw.convert("RGB"),
        inverted=inverted,
        bounding_box=(r_min, c_min, r_max, c_max),
    )
