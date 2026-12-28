"""Seeded pen movement, optical spacing and ink deposition for Paper Studio."""

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageFilter


@dataclass
class Glyph:
    character: str
    mask: np.ndarray
    bottom: int  # relative to the ruled baseline, including motion
    pace: float


class HandMotion:
    """Nearby strokes share movement, with smaller independent changes at each letter."""

    def __init__(self, rng: np.random.Generator, consistency: float):
        self.rng = rng
        self.amount = 1.5 - 0.7 * consistency
        self.state = rng.standard_normal(5)

    def step(self) -> np.ndarray:
        self.state = 0.86 * self.state + 0.51 * self.rng.standard_normal(5)
        motion = self.state + 0.42 * self.rng.standard_normal(5)
        return self.amount * np.tanh(motion)


def pair_spacing(left: Glyph, right: Glyph, spacing: float) -> int:
    """Measure facing edges at shared heights, including the actual baseline offsets."""
    a, b = left.mask, right.mask
    top = max(left.bottom - len(a), right.bottom - len(b))
    end = min(left.bottom, right.bottom)
    inset = 0.0
    if top < end:
        rows = np.arange(top, end)
        l = a[rows - left.bottom, ::-1] > 0.2
        r = b[rows - right.bottom] > 0.2
        shared = l.any(axis=1) & r.any(axis=1)
        if shared.any():
            gaps = (l.argmax(axis=1) + r.argmax(axis=1))[shared]
            inset = float(np.minimum(gaps, 9).mean())
    # Cropped masks include antialias padding. Keep boxes separate and
    # keep punctuation clear even at the tightest setting.
    gap = spacing + 1.5 + right.pace * 1.6 - inset
    if right.character in ".,;:":
        gap -= 1
    return max(1 if right.character in ".,;:!" else 0, round(gap))


# Paper grain, ink pooling, edge diffusion. Graphite shows more of the grain.
_MEDIA = {
    "ballpoint_blue": (0.026, 0.075, 0.035),
    "fountain_black": (0.012, 0.13, 0.13),
    "graphite_pencil": (0.115, 0.045, 0.02),
    "crimson_ink": (0.009, 0.065, 0.025),
}


def deposit(mask: np.ndarray, ink: str, opacity: float, radius: float,
            rng: np.random.Generator) -> np.ndarray:
    """Estimate ink buildup from nearby stroke coverage at bends and crossings."""
    grain, pooling, diffusion = _MEDIA[ink]
    image = Image.fromarray((mask * 255).round().astype(np.uint8))
    nearby = np.asarray(image.filter(ImageFilter.GaussianBlur(radius)), dtype=np.float32) / 255
    coverage = mask + diffusion * (nearby - mask)
    density = opacity + pooling * (nearby - 0.64)
    density += rng.normal(0, grain, mask.shape)
    return coverage * np.clip(density, 0.45, 1.0)
