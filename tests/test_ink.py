"""Regression checks for centerline tracing and subpixel pen rendering."""

import numpy as np
import pytest
import torch

from inference.ink import _trace, paint_ink
from inference.paper_renderer import _build_writer_profile, _normalize_glyph_with_uniform_nib


def test_bridge_requires_faint_ink_and_facing_tips() -> None:
    mask = np.zeros((24, 32), bool)
    mask[12, 3:13] = mask[12, 19:28] = True
    density = mask.astype(float)
    assert paint_ink(mask, density, 2)[12, 15] < 0.1
    density[12, 13:19] = 0.12
    assert paint_ink(mask, density, 2)[12, 3:28].min() > 0.9
    mask[12, 19:] = False
    mask[4:13, 19] = True
    assert paint_ink(mask, density, 2)[12, 15] < 0.1


def test_loop_and_crossbar_survive_smoothing() -> None:
    mask = np.zeros((32, 32), bool)
    mask[6:26, [6, 25]] = True
    mask[[6, 25], 6:26] = True
    loop, = _trace(mask)
    assert np.array_equal(loop[0], loop[-1])
    assert len(loop) == mask.sum() + 1
    mask[16, 6:26] = True
    ink = paint_ink(mask, mask, 2)
    assert ink[16, 6:26].min() > 0.9
    assert max(ink[11, 16], ink[21, 16]) < 0.03  # Lanczos edge ringing
    assert np.array_equal(ink, paint_ink(mask, mask, 2))


@pytest.mark.parametrize("ch", ["i", "j"])
def test_merged_dot_is_separated_from_stem(ch: str) -> None:
    glyph = torch.zeros(28, 28)
    glyph[3:23, 12:16] = 1
    glyph[7:9, 12:16] = 0.4
    profile = _build_writer_profile(seed=42, base_font_size=52)
    ink, drop = _normalize_glyph_with_uniform_nib(glyph, ch, profile)
    rows = ink.max(axis=1) > 0.5
    assert np.count_nonzero(np.diff(rows.astype(int), prepend=0) == 1) == 2
    assert (drop > 0) == (ch == "j")


def test_spur_removal_preserves_the_main_stroke() -> None:
    mask = np.zeros((24, 24), bool)
    mask[12, 3:21] = True
    mask[9:12, 12] = True
    path, = _trace(mask, prune_spurs=True)
    assert len(path) == 18
    assert (path[:, 1] == 12).all()


@pytest.mark.parametrize("size", [38, 52, 72])
def test_visible_lowercase_height_stays_below_capitals(size: int) -> None:
    """Even the tallest lowercase variation must fit below the shortest capital."""
    from dataclasses import replace

    profile = _build_writer_profile(seed=42, base_font_size=size)
    glyph = torch.zeros(28, 28)
    glyph[4:24, 17:20] = 1
    glyph[12:24, 8:11] = 1
    glyph[12:15, 8:20] = glyph[21:24, 8:20] = 1

    def height(ch: str, delta: int) -> int:
        local = replace(profile, cap_height_px=profile.cap_height_px + delta)
        ink, _ = _normalize_glyph_with_uniform_nib(glyph, ch, local)
        return int(np.ptp(np.flatnonzero(ink.max(axis=1) > 0.5))) + 1

    capital = height("A", -1)
    assert abs(capital - (profile.cap_height_px - 1)) <= 1
    assert all(height(ch, 1) < capital for ch in "abdfghijklpqty")
    assert height("a", 1) < height("d", 1)
