"""Regression tests for natural spacing, page limits and medium-specific ink."""

import numpy as np
import torch

from inference.generator import DigitGenerator
from inference.paper_renderer import INK_FORMULATIONS, render_handwritten_paper
from inference.writing import Glyph, HandMotion, deposit, pair_spacing
from models.cvae import ConditionalVAE


def test_optical_spacing_uses_contours_and_user_spacing() -> None:
    bar = Glyph("l", np.ones((16, 8)), 0, 0)
    wedge = Glyph("v", np.tri(16, 8, -4), 0, 0)
    assert pair_spacing(wedge, bar, 6) < pair_spacing(bar, bar, 6)
    assert pair_spacing(wedge, bar, 12) > pair_spacing(wedge, bar, 6)
    assert pair_spacing(wedge, bar, -4) >= 0


def test_motion_is_correlated_and_reproducible() -> None:
    def sample(seed: int) -> np.ndarray:
        hand = HandMotion(np.random.default_rng(seed), 0.85)
        return np.stack([hand.step() for _ in range(200)])

    a = sample(42)
    assert np.array_equal(a, sample(42))
    assert not np.array_equal(a, sample(7))
    assert np.abs(np.diff(a, axis=0)).mean() < np.abs(a[10:] - a[:-10]).mean()
    assert np.all(a.std(axis=0) > 0.1)


def test_ink_texture_preserves_solid_strokes_and_blank_paper() -> None:
    mask = np.zeros((30, 30), dtype=np.float32)
    mask[8:22, 8:22] = 1
    grain = {}
    for ink, spec in INK_FORMULATIONS.items():
        alpha = deposit(mask, ink, spec["opacity"], 2, np.random.default_rng(42))
        assert not alpha[0].any()
        assert alpha[9:21, 9:21].min() > 0.4
        grain[ink] = alpha[11:19, 11:19].std()
    assert grain["graphite_pencil"] > grain["ballpoint_blue"] > grain["fountain_black"]


def test_page_counts_only_written_letters_and_reports_overflow() -> None:
    gen = DigitGenerator(model=ConditionalVAE(num_classes=10, latent_dim=16), device="cpu")
    with torch.inference_mode():
        result = render_handwritten_paper(gen, "1\n" * 16 + "2!", seed=42)
    assert result.overflow
    assert result.lines_written == result.characters_written == 16
