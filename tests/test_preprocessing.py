"""Unit tests for handwritten digit image preprocessing and blank input handling."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from PIL import Image, ImageDraw

from data.preprocessing import preprocess_digit_image


def _draw_synthetic_digit(
    bg_color: int | tuple[int, ...],
    ink_color: int | tuple[int, ...],
    mode: str = "L",
    size: tuple[int, int] = (120, 100),
) -> Image.Image:
    """Create a synthetic handwritten digit '7'-like stroke on a canvas."""
    img = Image.new(mode, size, color=bg_color)
    draw = ImageDraw.Draw(img)
    draw.line([(25, 20), (85, 20), (45, 85)], fill=ink_color, width=10)
    return img


def test_preprocess_white_on_black_image() -> None:
    """Verify preprocessing produces a normalized (1, 1, 28, 28) tensor in [0, 1]."""
    img = _draw_synthetic_digit(bg_color=0, ink_color=255, mode="L")
    res = preprocess_digit_image(img)

    assert res.tensor.shape == (1, 1, 28, 28)
    assert res.tensor.dtype == torch.float32
    assert float(res.tensor.min().item()) >= 0.0
    assert float(res.tensor.max().item()) <= 1.0
    assert res.pil_image.size == (28, 28)
    assert res.pil_image.mode == "L"
    assert res.inverted is False


def test_preprocess_detects_and_inverts_dark_on_white_polarity() -> None:
    """Verify dark strokes drawn on a white background are automatically inverted to white-on-black."""
    img_dark_on_light = _draw_synthetic_digit(bg_color=255, ink_color=0, mode="L")
    res = preprocess_digit_image(img_dark_on_light)

    assert res.inverted is True
    assert res.tensor.shape == (1, 1, 28, 28)
    # Border pixels of the 28x28 canvas should be black (0.0) and center region should have ink
    border_sum = float(res.tensor[0, 0, 0, :].sum() + res.tensor[0, 0, -1, :].sum())
    assert border_sum == 0.0
    assert float(res.tensor.max().item()) > 0.8


def test_preprocess_handles_rgba_transparent_background() -> None:
    """Verify transparent RGBA canvases with dark or bright opaque strokes are handled cleanly."""
    rgba_dark_stroke = _draw_synthetic_digit(
        bg_color=(0, 0, 0, 0),
        ink_color=(15, 15, 15, 255),
        mode="RGBA",
    )
    res_dark = preprocess_digit_image(rgba_dark_stroke)
    assert res_dark.tensor.shape == (1, 1, 28, 28)
    assert float(res_dark.tensor.max().item()) > 0.8

    rgba_light_stroke = _draw_synthetic_digit(
        bg_color=(0, 0, 0, 0),
        ink_color=(250, 250, 250, 255),
        mode="RGBA",
    )
    res_light = preprocess_digit_image(rgba_light_stroke)
    assert res_light.tensor.shape == (1, 1, 28, 28)
    assert float(res_light.tensor.max().item()) > 0.8

    # Also test fully opaque RGBA (white opaque background with black opaque stroke, as sent by Gradio 6 Sketchpad)
    rgba_opaque_white_bg = _draw_synthetic_digit(
        bg_color=(255, 255, 255, 255),
        ink_color=(0, 0, 0, 255),
        mode="RGBA",
    )
    sketchpad_dict = {
        "background": Image.new("RGBA", (120, 100), color=(255, 255, 255, 255)),
        "layers": [rgba_dark_stroke],
        "composite": rgba_opaque_white_bg,
    }
    res_sketchpad = preprocess_digit_image(sketchpad_dict)
    assert res_sketchpad.tensor.shape == (1, 1, 28, 28)
    assert res_sketchpad.inverted is True
    assert float(res_sketchpad.tensor.max().item()) > 0.8


def test_preprocess_fits_within_20x20_box_and_centers_by_mass() -> None:
    """Verify the cropped and resized digit fits inside a 20x20 bounding box centered on 28x28."""
    # Draw an off-center rectangle in the top-left corner of a large canvas
    canvas = np.zeros((160, 160), dtype=np.uint8)
    canvas[10:70, 15:45] = 255  # 60x30 rectangle (2:1 aspect ratio)
    res = preprocess_digit_image(canvas)

    arr = res.tensor.squeeze().numpy()
    rows, cols = np.where(arr > 0.05)
    span_h = int(rows.max() - rows.min() + 1)
    span_w = int(cols.max() - cols.min() + 1)

    assert span_h <= 20
    assert span_w <= 20
    # Center of mass should lie near the center of the 28x28 canvas (~13.5)
    total = float(arr.sum())
    com_r = float((arr * np.arange(28)[:, None]).sum() / total)
    com_c = float((arr * np.arange(28)[None, :]).sum() / total)
    assert abs(com_r - 13.5) <= 1.5
    assert abs(com_c - 13.5) <= 1.5


def test_preprocess_rejects_blank_and_invalid_inputs() -> None:
    """Verify blank images (all black, all white, transparent empty, or None) raise ValueError."""
    with pytest.raises(ValueError, match="No image provided"):
        preprocess_digit_image(None)

    blank_black = Image.new("L", (100, 100), color=0)
    with pytest.raises(ValueError, match="blank"):
        preprocess_digit_image(blank_black)

    blank_white = Image.new("RGB", (100, 100), color=(255, 255, 255))
    with pytest.raises(ValueError, match="blank"):
        preprocess_digit_image(blank_white)

    blank_transparent = Image.new("RGBA", (100, 100), color=(0, 0, 0, 0))
    with pytest.raises(ValueError, match="blank"):
        preprocess_digit_image(blank_transparent)
