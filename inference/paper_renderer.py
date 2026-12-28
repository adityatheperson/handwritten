"""Deterministic preset paper template renderer and multi-line handwritten ink compositor.

Renders five exact geometric stationery substrates (never AI-generated or randomized)
and composites 62-class CVAE handwriting aligned to the paper's ruled baselines with:
1. Distinct Writer Hand Profiles per seed: samples a writer's latent style manifold in
   the CVAE's 32-D latent space (via encoded writer style prototypes + latent offset)
   paired with document-consistent pen-nib thickness, slant shear, x-height ratio, and
   character width proportions.
2. Smoothed centerlines painted with a document-wide round nib and tapered tips.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

from config import PathConfig
from data.human_font_dataset import _render_canonical_glyph_28x28, ensure_handwriting_fonts
from inference.anchors import Anchor, match_anchors
from inference.generator import DigitGenerator
from inference.ink import paint_ink
from inference.recognizer import DigitRecognizer
from inference.writing import Glyph, HandMotion, deposit, pair_spacing
from utils.charmap import char_to_index, get_vocabulary

# 2x Retina canvas dimensions
SHEET_WIDTH = 1360
SHEET_HEIGHT = 1760
HEADER_TOP_Y = 144
LINE_PITCH = 92
LEFT_MARGIN_X = 136
TEXT_START_X = 168
TEXT_MAX_X = 1296
MAX_LINES = 16

PAPER_PRESETS: dict[str, dict[str, Any]] = {
    "college_ruled": {
        "id": "college_ruled",
        "label": "College Ruled",
        "pitch_label": "7.1mm Pitch",
        "bg_rgb": (255, 255, 255),
        "rule_rgb": (191, 216, 242),
        "margin_rgb": (224, 122, 114),
    },
    "graph_paper": {
        "id": "graph_paper",
        "label": "5mm Quad Graph",
        "pitch_label": "5.0mm Grid",
        "bg_rgb": (255, 255, 255),
        "minor_rgb": (228, 238, 248),
        "major_rgb": (184, 210, 236),
        "margin_rgb": (160, 192, 224),
    },
    "dot_grid": {
        "id": "dot_grid",
        "label": "Dot Matrix Grid",
        "pitch_label": "5.0mm Dots",
        "bg_rgb": (252, 252, 250),
        "dot_rgb": (148, 163, 184),
    },
    "legal_pad": {
        "id": "legal_pad",
        "label": "Yellow Legal Pad",
        "pitch_label": "8.7mm Legal",
        "bg_rgb": (254, 249, 205),
        "rule_rgb": (165, 202, 240),
        "margin_rgb": (218, 104, 96),
    },
    "archival_blank": {
        "id": "archival_blank",
        "label": "Archival Blank",
        "pitch_label": "Unruled Sheet",
        "bg_rgb": (250, 249, 245),
    },
}

INK_FORMULATIONS: dict[str, dict[str, Any]] = {
    "ballpoint_blue": {
        "id": "ballpoint_blue",
        "label": "Ballpoint Blue",
        "rgb": (27, 59, 111),
        "hex": "#1B3B6F",
        "opacity": 0.93,
    },
    "fountain_black": {
        "id": "fountain_black",
        "label": "Fountain Black",
        "rgb": (24, 26, 31),
        "hex": "#181A1F",
        "opacity": 0.95,
    },
    "graphite_pencil": {
        "id": "graphite_pencil",
        "label": "Graphite 2B",
        "rgb": (75, 82, 94),
        "hex": "#4B525E",
        "opacity": 0.84,
    },
    "crimson_ink": {
        "id": "crimson_ink",
        "label": "Crimson Ink",
        "rgb": (153, 27, 27),
        "hex": "#991B1B",
        "opacity": 0.91,
    },
}

SUPPORTED_PUNCTUATION = {".", ",", "-", "—", ":", ";", "'", "!"}
ASCENDER_LOWERCASE = {"b", "d", "f", "h", "k", "l"}
HALF_ASCENDER_LOWERCASE = {"t", "i"}
DESCENDER_LOWERCASE = {"g", "j", "p", "q", "y"}

# In-memory cache of CVAE-encoded writer latent manifolds keyed by (id(model), num_classes)
_WRITER_LATENT_BANK_CACHE: dict[tuple[int, int], torch.Tensor] = {}


@dataclass
class WriterHandProfile:
    """Coherent document-level handwriting traits derived deterministically from a writer seed."""

    nib_radius: float  # Constant across the whole document, varies across writers [1.55..2.50]
    slant_shear: float  # Horizontal slant shear [-0.14..+0.24]
    x_height_ratio: float  # Lowercase x-height relative to cap height [0.55..0.68]
    width_scale: float  # Character horizontal proportion multiplier [0.85..1.16]
    cap_height_px: int  # Writer's overall handwriting size [46..58]
    baseline_wave_px: float  # Subtle natural baseline drift [0.5..2.2]
    primary_writer_idx: int
    secondary_writer_idx: int
    blend_weight: float


@dataclass
class RenderedPaperResult:
    """Output container from rendering handwritten text onto a preset stationery sheet."""

    image: Image.Image
    paper_type: str
    ink_color: str
    lines_written: int
    characters_written: int
    temperature: float
    style_consistency: float
    baselines_y: list[int]
    overflow: bool = False


def _get_encoded_writer_latent_bank(generator: DigitGenerator) -> torch.Tensor | None:
    """Encode the curated human handwriting reference hands into the CVAE's 32-D latent space.

    Returns a tensor of shape ``(num_writers, num_classes, latent_dim)`` containing the
    exact CVAE encoder mean ``mu`` for every character class across each human writer hand.
    Cached in memory after the first ~40ms forward pass.
    """
    if generator.model is None or generator.num_classes < 47:
        return None

    cache_key = (id(generator.model), generator.num_classes)
    if cache_key in _WRITER_LATENT_BANK_CACHE:
        return _WRITER_LATENT_BANK_CACHE[cache_key]

    fonts_dir = PathConfig().datasets_dir / "handwriting_fonts"
    if not fonts_dir.is_dir():
        return None

    try:
        font_paths = ensure_handwriting_fonts(fonts_dir)
    except Exception:
        return None

    fonts: list[ImageFont.FreeTypeFont] = []
    for fp in font_paths:
        try:
            fonts.append(ImageFont.truetype(str(fp), size=52))
        except Exception:
            continue

    if not fonts:
        return None

    vocab = get_vocabulary(generator.num_classes)
    num_w = len(fonts)
    num_c = generator.num_classes

    glyphs = np.zeros((num_w * num_c, 1, 28, 28), dtype=np.float32)
    labels = np.zeros((num_w * num_c,), dtype=np.int64)
    idx = 0
    for w_i, font in enumerate(fonts):
        for c_i in range(num_c):
            ch = vocab[c_i]
            glyphs[idx, 0] = _render_canonical_glyph_28x28(ch, font)
            labels[idx] = c_i
            idx += 1

    glyph_t = torch.from_numpy(glyphs).to(generator.device)
    label_t = torch.from_numpy(labels).to(generator.device)

    generator.model.eval()
    with torch.inference_mode():
        mu, _ = generator.model.encode(glyph_t, label_t)

    bank = mu.detach().cpu().view(num_w, num_c, generator.latent_dim)
    _WRITER_LATENT_BANK_CACHE[cache_key] = bank
    return bank


def _build_writer_profile(
    seed: int | None,
    base_font_size: int,
    num_writers: int = 24,
) -> WriterHandProfile:
    """Derive a distinctive, coherent single-writer personality from ``seed``."""
    rng = np.random.default_rng(seed if seed is not None else None)

    primary_idx = int(rng.integers(0, max(1, num_writers)))
    secondary_idx = int(rng.integers(0, max(1, num_writers)))
    # Sharp blend weight [0.0..0.28] so each seed preserves a distinct character style
    blend = float(rng.uniform(0.0, 0.28))

    nib_radius = float(rng.uniform(1.55, 2.45))
    slant_shear = float(rng.uniform(-0.14, 0.24))
    x_height_ratio = float(rng.uniform(0.54, 0.68))
    width_scale = float(rng.uniform(0.84, 1.16))
    size_delta = int(rng.integers(-5, 7))
    cap_height = int(np.clip(base_font_size + size_delta, 42, 62))
    baseline_wave = float(rng.uniform(0.6, 2.0))

    return WriterHandProfile(
        nib_radius=nib_radius,
        slant_shear=slant_shear,
        x_height_ratio=x_height_ratio,
        width_scale=width_scale,
        cap_height_px=cap_height,
        baseline_wave_px=baseline_wave,
        primary_writer_idx=primary_idx,
        secondary_writer_idx=secondary_idx,
        blend_weight=blend,
    )


def render_preset_paper_background(paper_type: str = "college_ruled") -> Image.Image:
    """Render an exact, deterministic stationery sheet at 1360x1760 (2x Retina)."""
    preset = PAPER_PRESETS.get(paper_type, PAPER_PRESETS["college_ruled"])
    bg_rgb = preset["bg_rgb"]
    sheet = Image.new("RGB", (SHEET_WIDTH, SHEET_HEIGHT), color=bg_rgb)
    draw = ImageDraw.Draw(sheet)

    if paper_type == "college_ruled":
        rule_rgb = preset["rule_rgb"]
        margin_rgb = preset["margin_rgb"]
        for line_idx in range(MAX_LINES + 1):
            y = HEADER_TOP_Y + line_idx * LINE_PITCH
            draw.line([(0, y), (SHEET_WIDTH, y)], fill=rule_rgb, width=2)
        draw.line([(LEFT_MARGIN_X, 0), (LEFT_MARGIN_X, SHEET_HEIGHT)], fill=margin_rgb, width=2)

    elif paper_type == "graph_paper":
        minor_rgb = preset["minor_rgb"]
        major_rgb = preset["major_rgb"]
        sub_step = LINE_PITCH // 4  # 23px
        for x in range(LEFT_MARGIN_X % sub_step, SHEET_WIDTH, sub_step):
            is_major = ((x - LEFT_MARGIN_X) % LINE_PITCH) == 0
            color = major_rgb if is_major else minor_rgb
            width = 2 if is_major else 1
            draw.line([(x, 0), (x, SHEET_HEIGHT)], fill=color, width=width)
        for y in range(HEADER_TOP_Y % sub_step, SHEET_HEIGHT, sub_step):
            is_major = ((y - HEADER_TOP_Y) % LINE_PITCH) == 0
            color = major_rgb if is_major else minor_rgb
            width = 2 if is_major else 1
            draw.line([(0, y), (SHEET_WIDTH, y)], fill=color, width=width)

    elif paper_type == "dot_grid":
        dot_rgb = preset["dot_rgb"]
        sub_step = LINE_PITCH // 2  # 46px
        for y in range(HEADER_TOP_Y, SHEET_HEIGHT - 40, sub_step):
            for x in range(LEFT_MARGIN_X, SHEET_WIDTH - 40, sub_step):
                draw.ellipse([(x - 2, y - 2), (x + 2, y + 2)], fill=dot_rgb)

    elif paper_type == "legal_pad":
        rule_rgb = preset["rule_rgb"]
        margin_rgb = preset["margin_rgb"]
        draw.line([(0, HEADER_TOP_Y - 6), (SHEET_WIDTH, HEADER_TOP_Y - 6)], fill=margin_rgb, width=2)
        draw.line([(0, HEADER_TOP_Y), (SHEET_WIDTH, HEADER_TOP_Y)], fill=margin_rgb, width=3)
        for line_idx in range(1, MAX_LINES + 1):
            y = HEADER_TOP_Y + line_idx * LINE_PITCH
            draw.line([(0, y), (SHEET_WIDTH, y)], fill=rule_rgb, width=2)
        draw.line([(LEFT_MARGIN_X - 5, 0), (LEFT_MARGIN_X - 5, SHEET_HEIGHT)], fill=margin_rgb, width=2)
        draw.line([(LEFT_MARGIN_X + 3, 0), (LEFT_MARGIN_X + 3, SHEET_HEIGHT)], fill=margin_rgb, width=2)

    return sheet


def _typographic_metrics(
    ch: str,
    cap_height: int,
    x_height_ratio: float = 0.62,
) -> tuple[int, int]:
    """Return ``(target_ink_height_px, baseline_descender_offset_px)`` for a character."""
    if not ch.islower():
        return cap_height, 0
    if ch in ASCENDER_LOWERCASE:
        return int(round(cap_height * 0.90)), 0
    if ch in HALF_ASCENDER_LOWERCASE:
        return int(round(cap_height * min(0.86, x_height_ratio + 0.18))), 0
    if ch in DESCENDER_LOWERCASE:
        desc_drop = int(round(cap_height * 0.25))
        total_h = int(round(cap_height * x_height_ratio)) + desc_drop
        if ch == "j":
            total_h += round(cap_height * 0.14)
        total_h = min(total_h, round(cap_height * 0.91))
        return total_h, desc_drop
    return int(round(cap_height * x_height_ratio)), 0


def _zhang_suen_skeleton_2d(mask: torch.Tensor) -> torch.Tensor:
    """Extract the 1-pixel medial centerline skeleton of a 2D binary tensor (1, 1, H, W)."""
    img = (mask > 0.5).float()
    dilated = F.max_pool2d(img, kernel_size=3, stride=1, padding=1)
    closed = -F.max_pool2d(-dilated, kernel_size=3, stride=1, padding=1)
    img = F.pad(closed, (1, 1, 1, 1), mode="constant", value=0.0)

    for _ in range(24):
        changed = False
        for step in (1, 2):
            p2 = img[:, :, :-2, 1:-1]
            p3 = img[:, :, :-2, 2:]
            p4 = img[:, :, 1:-1, 2:]
            p5 = img[:, :, 2:, 2:]
            p6 = img[:, :, 2:, 1:-1]
            p7 = img[:, :, 2:, :-2]
            p8 = img[:, :, 1:-1, :-2]
            p9 = img[:, :, :-2, :-2]
            p1 = img[:, :, 1:-1, 1:-1]

            neighbors = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
            transitions = (
                ((p2 == 0) & (p3 == 1)).float()
                + ((p3 == 0) & (p4 == 1)).float()
                + ((p4 == 0) & (p5 == 1)).float()
                + ((p5 == 0) & (p6 == 1)).float()
                + ((p6 == 0) & (p7 == 1)).float()
                + ((p7 == 0) & (p8 == 1)).float()
                + ((p8 == 0) & (p9 == 1)).float()
                + ((p9 == 0) & (p2 == 1)).float()
            )
            cond_b = (neighbors >= 2) & (neighbors <= 6)
            cond_a = transitions == 1
            if step == 1:
                cond_c = (p2 * p4 * p6) == 0
                cond_d = (p4 * p6 * p8) == 0
            else:
                cond_c = (p2 * p4 * p8) == 0
                cond_d = (p2 * p6 * p8) == 0

            remove = (p1 == 1) & cond_a & cond_b & cond_c & cond_d
            if remove.any():
                changed = True
                img[:, :, 1:-1, 1:-1] = torch.where(remove, torch.zeros_like(p1), p1)
        if not changed:
            break

    return img[:, :, 1:-1, 1:-1]


def _dilate_skeleton_with_pen_nib(
    skeleton: torch.Tensor,
    nib_radius: float = 2.05,
) -> torch.Tensor:
    """Sweep an anti-aliased circular pen nib of ``nib_radius`` along a 1-pixel skeleton."""
    r_int = int(np.ceil(nib_radius + 1.0))
    k_size = 2 * r_int + 1
    coords = torch.arange(-r_int, r_int + 1, device=skeleton.device, dtype=skeleton.dtype)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    dist = torch.sqrt(yy**2 + xx**2)

    nib_kernel = torch.clamp((nib_radius + 0.6 - dist) / 1.2, 0.0, 1.0)
    nib_flat = nib_kernel.view(1, k_size * k_size, 1)

    padded = F.pad(skeleton, (r_int, r_int, r_int, r_int), mode="constant", value=0.0)
    patches = F.unfold(padded, kernel_size=k_size)
    dilated, _ = (patches * nib_flat).max(dim=1, keepdim=True)
    return dilated.view_as(skeleton)


def _normalize_glyph_with_uniform_nib(
    raw_tensor_2d: torch.Tensor,
    ch: str,
    profile: WriterHandProfile,
    num_classes: int = 62,
    rotation: float = 0.0,
) -> tuple[np.ndarray, int]:
    """Scale a 28x28 CVAE glyph to the writer's typographic profile, apply writer slant,
    and reconstruct with the writer's constant pen-nib diameter.
    """
    target_h, descender_offset = _typographic_metrics(
        ch,
        cap_height=profile.cap_height_px,
        x_height_ratio=profile.x_height_ratio,
    )
    dotted = ch == "i" or (ch == "j" and num_classes == 62)
    stem_target_h = target_h
    if dotted:
        stem_target_h = round(profile.cap_height_px * profile.x_height_ratio) + descender_offset

    arr = raw_tensor_2d.detach().cpu().float().squeeze().numpy()
    peak = float(arr.max())
    if peak > 1e-4:
        arr = arr / peak

    fg_rows, fg_cols = np.where(arr > 0.24)
    if fg_rows.size == 0 or fg_cols.size == 0:
        fg_rows, fg_cols = np.where(arr > 0.10)
    if fg_rows.size == 0 or fg_cols.size == 0:
        return np.zeros((target_h, max(8, target_h // 2)), dtype=np.float32), descender_offset

    r0, r1 = int(fg_rows.min()), int(fg_rows.max()) + 1
    c0, c1 = int(fg_cols.min()), int(fg_cols.max()) + 1
    if dotted and num_classes == 62 and r1 - r0 >= 10:
        # Decoder blur often merges the dot with the stem. Split at the
        # upper density valley and place a single nib impression after tracing.
        rows = arr[r0:r1].max(axis=1)
        lo, hi = len(rows) // 7, len(rows) // 3
        split = lo + int(rows[lo:hi].argmin())
        if rows[split] < rows[:split].max():
            r0 += split + 1
    cropped = arr[r0:r1, c0:c1]
    raw_h, raw_w = cropped.shape

    aspect = (float(raw_w) / float(max(1, raw_h))) * profile.width_scale
    if ch in ("1", "I", "l", "i"):
        aspect = min(aspect, 0.38 * profile.width_scale)
    else:
        aspect = float(np.clip(aspect, 0.32, 1.35))

    target_w = max(5, int(round(stem_target_h * aspect)))

    slant_pad = int(np.ceil(abs(profile.slant_shear) * stem_target_h)) + 10
    pad_y = 16
    crop_t = torch.from_numpy(cropped).float().view(1, 1, raw_h, raw_w)
    up_t = F.interpolate(
        crop_t,
        size=(stem_target_h, target_w),
        mode="bicubic",
        align_corners=False,
    ).clamp(0.0, 1.0)
    padded_t = F.pad(up_t, (slant_pad, slant_pad, pad_y, pad_y), mode="constant", value=0.0)

    # Apply the writer's coherent horizontal slant shear
    if abs(profile.slant_shear) > 0.01 or rotation:
        ratio = padded_t.shape[-1] / padded_t.shape[-2]
        # Small-angle inverse rotation in normalized grid coordinates.
        shear = profile.slant_shear + rotation / ratio
        theta = torch.tensor(
            [[[1.0, shear, 0.0], [-rotation * ratio, 1.0, 0.0]]],
            dtype=torch.float32,
        )
        grid = F.affine_grid(theta, padded_t.size(), align_corners=False)
        padded_t = F.grid_sample(
            padded_t,
            grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        )

    coords = torch.arange(-3, 4, dtype=torch.float32)
    g1d = torch.exp(-(coords**2) / (2.0 * 1.40 * 1.40))
    g1d = g1d / g1d.sum()
    smoothed = F.conv2d(F.pad(padded_t, (0, 0, 3, 3), mode="replicate"), g1d.view(1, 1, 7, 1))
    smoothed = F.conv2d(F.pad(smoothed, (3, 3, 0, 0), mode="replicate"), g1d.view(1, 1, 1, 7))

    s_max = float(smoothed.max().item())
    if s_max > 1e-4:
        smoothed = smoothed / s_max

    # Lower the cutoff modestly for faint strokes, while keeping strong
    # strokes narrow enough to retain openings and counters.
    density = smoothed[0, 0].numpy()
    local_peak = F.max_pool2d(smoothed, 9, stride=1, padding=4)
    # The lower opening of e tends to fill in at the standard cutoff.
    cutoff = (0.33 * local_peak).clamp(min=0.22)
    if ch == "e":
        cutoff = 0.43
    binary_mask = (smoothed >= cutoff).float()
    skeleton = _zhang_suen_skeleton_2d(binary_mask)[0, 0].numpy().astype(bool)
    if dotted and skeleton.any():
        top = int(np.nonzero(skeleton)[0].min())
        gap = max(7, round(profile.cap_height_px * 0.16))
        col = round(np.flatnonzero(skeleton[top]).mean() + profile.slant_shear * gap)
        skeleton[top - gap, np.clip(col, 0, skeleton.shape[1] - 1)] = True

    out_np = paint_ink(
        skeleton, density, profile.nib_radius, prune_spurs=ch in "MWNVvw", target_height=target_h
    )
    active_r, active_c = np.where(out_np > 0.04)
    if active_r.size > 0 and active_c.size > 0:
        ar0 = max(0, int(active_r.min()) - 1)
        ar1 = min(out_np.shape[0], int(active_r.max()) + 2)
        ac0 = max(0, int(active_c.min()) - 1)
        ac1 = min(out_np.shape[1], int(active_c.max()) + 2)
        out_np = out_np[ar0:ar1, ac0:ac1]

    return np.clip(out_np, 0.0, 1.0), descender_offset


def _synthesize_punctuation_glyph(
    ch: str,
    cap_height: int,
    nib_radius: float = 2.05,
) -> tuple[np.ndarray, int]:
    """Render punctuation with the exact same pen-nib stroke diameter as the writer's letters."""
    canvas_size = cap_height + 12
    skel = torch.zeros((1, 1, canvas_size, canvas_size), dtype=torch.float32)
    cx = canvas_size // 2

    if ch == ".":
        skel[0, 0, canvas_size - 8, cx] = 1.0
        offset_y = 0
    elif ch == ",":
        for i in range(6):
            skel[0, 0, canvas_size - 10 + i, cx - (i // 2)] = 1.0
        offset_y = int(round(cap_height * 0.08))
    elif ch in ("-", "—"):
        span = max(6, cap_height // 4)
        skel[0, 0, canvas_size // 2, cx - span : cx + span + 1] = 1.0
        offset_y = -int(round(cap_height * 0.28))
    elif ch in (":", ";"):
        skel[0, 0, int(canvas_size * 0.48), cx] = 1.0
        skel[0, 0, canvas_size - 8, cx] = 1.0
        offset_y = 0
    elif ch == "'":
        for i in range(6):
            skel[0, 0, 8 + i, cx - (i // 3)] = 1.0
        offset_y = -int(round(cap_height * 0.54))
    else:  # '!'
        skel[0, 0, 8 : int(canvas_size * 0.68), cx] = 1.0
        skel[0, 0, canvas_size - 8, cx] = 1.0
        offset_y = 0

    dilated = _dilate_skeleton_with_pen_nib(skel, nib_radius=nib_radius)
    arr = dilated.squeeze().numpy()
    rows, cols = np.where(arr > 0.04)
    if rows.size > 0 and cols.size > 0:
        r0 = max(0, int(rows.min()) - 1)
        r1 = min(canvas_size, int(rows.max()) + 2)
        c0 = max(0, int(cols.min()) - 1)
        c1 = min(canvas_size, int(cols.max()) + 2)
        return arr[r0:r1, c0:c1], offset_y
    return arr[:8, :8], 0


def render_handwritten_paper(
    generator: DigitGenerator,
    text: str,
    paper_type: str = "college_ruled",
    ink_color: str = "ballpoint_blue",
    temperature: float = 0.45,
    style_consistency: float = 0.85,
    letter_spacing: int = 6,
    font_size_px: int = 52,
    nib_radius: float | None = None,
    seed: int | None = 42,
    base_z: torch.Tensor | None = None,
    recognizer: DigitRecognizer | None = None,
    best_of_k: int = 2,
    output_path: str | Path | None = None,
    anchors: list[Anchor] | None = None,
) -> RenderedPaperResult:
    """Synthesize multi-line handwritten text with distinct per-seed writer personalities
    and a consistent pen nib across the document.
    """
    if paper_type not in PAPER_PRESETS:
        raise ValueError(
            f"Unsupported paper_type {paper_type!r}. Choose from {list(PAPER_PRESETS)}."
        )
    if ink_color not in INK_FORMULATIONS:
        raise ValueError(
            f"Unsupported ink_color {ink_color!r}. Choose from {list(INK_FORMULATIONS)}."
        )

    sheet_pil = render_preset_paper_background(paper_type)
    sheet_arr = np.asarray(sheet_pil, dtype=np.float32)

    ink_spec = INK_FORMULATIONS[ink_color]
    ink_rgb = np.array(ink_spec["rgb"], dtype=np.float32).reshape(1, 1, 3)
    ink_opacity = float(ink_spec["opacity"])

    baselines_y = [HEADER_TOP_Y + (i + 1) * LINE_PITCH for i in range(MAX_LINES)]

    raw_paragraphs = (text or "").splitlines()
    emnist_chars: list[str] = []
    for para in raw_paragraphs:
        for ch in para:
            if (generator.num_classes <= 10 and ch.isdigit()) or (
                generator.num_classes > 10 and ch.isalnum()
            ):
                emnist_chars.append(ch)

    if not emnist_chars:
        final_empty = Image.fromarray(sheet_arr.round().astype(np.uint8), mode="RGB")
        if output_path is not None:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            final_empty.save(output_path, format="PNG")
        return RenderedPaperResult(
            image=final_empty,
            paper_type=paper_type,
            ink_color=ink_color,
            lines_written=0,
            characters_written=0,
            temperature=temperature,
            style_consistency=style_consistency,
            baselines_y=baselines_y,
        )

    writer_bank = _get_encoded_writer_latent_bank(generator)
    num_writers = int(writer_bank.shape[0]) if writer_bank is not None else 24
    profile = _build_writer_profile(
        seed=seed,
        base_font_size=int(np.clip(font_size_px, 38, 72)),
        num_writers=num_writers,
    )
    if nib_radius is not None:
        profile.nib_radius = float(nib_radius)

    total_glyphs = len(emnist_chars)
    class_labels = torch.tensor(
        [
            char_to_index(
                "I" if (ch == "l" and generator.num_classes == 47) else ch,
                num_classes=generator.num_classes,
            )
            for ch in emnist_chars
        ],
        dtype=torch.long,
    )

    if anchors:
        table, lean, width = match_anchors(generator, anchors, writer_bank)
        char_anchor_z = table[class_labels]
        profile.slant_shear = 0.22 * profile.slant_shear + lean
        profile.width_scale = (1 + 0.25 * (profile.width_scale - 1)) * float(np.exp(width))
    elif base_z is not None:
        char_anchor_z = base_z.detach().cpu().float().view(1, -1).repeat(total_glyphs, 1)
    elif writer_bank is not None:
        w1_latents = writer_bank[profile.primary_writer_idx, class_labels]  # (N, 32)
        w2_latents = writer_bank[profile.secondary_writer_idx, class_labels]  # (N, 32)
        blended_manifold = (
            1.0 - profile.blend_weight
        ) * w1_latents + profile.blend_weight * w2_latents
        global_writer_shift = generator.sample_latents(
            count=1,
            temperature=0.30,
            seed=seed,
        )
        char_anchor_z = blended_manifold + global_writer_shift
    else:
        # Full-shell writer latent vector (T=1.2) so different seeds stay visually distinct
        writer_z = generator.sample_latents(count=1, temperature=1.20, seed=seed)
        char_anchor_z = writer_z.repeat(total_glyphs, 1)

    # Add subtle per-character micro-variation scaled by `temperature` (default 0.45)
    # and `(1 - style_consistency * 0.75)` so characters on the same page look hand-written
    # rather than stamped, WITHOUT collapsing back to the origin!
    micro_scale = float(temperature) * max(0.12, 1.0 - 0.75 * float(style_consistency))
    micro_noise = generator.sample_latents(
        count=total_glyphs,
        temperature=micro_scale,
        seed=(seed + 31) if seed is not None else None,
    )
    final_latents = char_anchor_z + micro_noise

    decoded = generator.decode_latents(
        z=final_latents,
        labels=class_labels,
        sharpen_strength=0.0,
    )
    selected_tensors = decoded.tensors

    motion_seed, ink_seed = np.random.SeedSequence(seed).spawn(2)
    motion = HandMotion(np.random.default_rng(motion_seed), style_consistency)
    ink_rng = np.random.default_rng(ink_seed)
    decoded_cursor = 0
    paragraphs_words: list[list[list[Glyph]]] = []

    for para in raw_paragraphs:
        words_in_para: list[list[Glyph]] = []
        current_word: list[Glyph] = []

        for ch in para:
            if ch in (" ", "\t"):
                if current_word:
                    words_in_para.append(current_word)
                    current_word = []
                continue

            is_emnist_char = (generator.num_classes <= 10 and ch.isdigit()) or (
                generator.num_classes > 10 and ch.isalnum()
            )
            if not is_emnist_char and ch not in SUPPORTED_PUNCTUATION:
                continue
            drift, height, tilt, pace, width = motion.step()
            if is_emnist_char:
                # Vary the input geometry before tracing to preserve the writer's nib.
                local = replace(
                    profile,
                    cap_height_px=profile.cap_height_px + round(np.clip(height, -1, 1)),
                    slant_shear=profile.slant_shear + 0.045 * tilt,
                    width_scale=profile.width_scale * (1 + 0.052 * width),
                )
                cropped, descender = _normalize_glyph_with_uniform_nib(
                    selected_tensors[decoded_cursor], ch, local, generator.num_classes,
                    rotation=0.042 * tilt,
                )
                decoded_cursor += 1
            else:
                cropped, descender = _synthesize_punctuation_glyph(
                    ch, profile.cap_height_px, profile.nib_radius
                )
            bottom = descender + round(np.clip(drift * profile.baseline_wave_px, -1, 1))
            current_word.append(Glyph(ch, cropped, bottom, pace))

        if current_word:
            words_in_para.append(current_word)
        paragraphs_words.append(words_in_para)

    spacing = letter_spacing * profile.width_scale
    space = max(18, round(profile.cap_height_px * 0.39 * profile.width_scale))
    line_idx = 0
    occupied = set()
    written = 0
    marks = 0
    for paragraph in paragraphs_words:
        cursor = TEXT_START_X
        for word in paragraph:
            if line_idx >= MAX_LINES:
                break
            gaps = [0] + [pair_spacing(a, b, spacing) for a, b in zip(word, word[1:])]
            word_width = sum(g.mask.shape[1] for g in word) + sum(gaps)
            if cursor > TEXT_START_X and cursor + word_width > TEXT_MAX_X:
                line_idx += 1
                cursor = TEXT_START_X

            for glyph, gap in zip(word, gaps):
                h, w = glyph.mask.shape
                cursor += gap
                if cursor + w > TEXT_MAX_X:
                    line_idx += 1
                    cursor = TEXT_START_X
                if line_idx >= MAX_LINES:
                    break
                bottom = baselines_y[line_idx] - 2 + glyph.bottom
                alpha = deposit(
                    glyph.mask, ink_color, ink_opacity, profile.nib_radius, ink_rng
                )[:, :, None]
                patch = sheet_arr[bottom - h:bottom, cursor:cursor + w]
                patch[:] = patch * (1 - alpha) + ink_rgb * alpha
                occupied.add(line_idx)
                written += int(glyph.character.isalnum())
                marks += 1
                cursor += w
            cursor += space + round(spacing + 3 * word[-1].pace)
        line_idx += 1

    final_img = Image.fromarray(np.clip(sheet_arr, 0.0, 255.0).round().astype(np.uint8), mode="RGB")
    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        final_img.save(out_p, format="PNG")

    return RenderedPaperResult(
        image=final_img,
        paper_type=paper_type,
        ink_color=ink_color,
        lines_written=len(occupied),
        characters_written=written,
        overflow=marks < sum(len(w) for para in paragraphs_words for w in para),
        temperature=temperature,
        style_consistency=style_consistency,
        baselines_y=baselines_y,
    )
