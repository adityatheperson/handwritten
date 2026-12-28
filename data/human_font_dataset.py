"""62-Class Human Handwriting Font Corpus & Hybrid Dataset Builder.

Synthesizes a 62-class (0–9, A–Z, a–z) handwritten character dataset from 24 curated
open-source human handwriting fonts (Caveat, Patrick Hand, Kalam, Indie Flower,
Architects Daughter, Gochi Hand, Reenie Beanie, etc.) with vectorized affine slant,
rotation, aspect-ratio, and stroke variations.
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import Dataset

from data.preprocessing import _shift_by_center_of_mass
from utils.charmap import EMNIST_BYCLASS_CHARS
from utils.seed import make_torch_generator


class IntLabelTensorDataset(Dataset):
    """In-memory Tensor dataset returning ``(image_tensor, int_label)`` like torchvision datasets."""

    def __init__(self, images: torch.Tensor, labels: torch.Tensor) -> None:
        self.images = images
        self.labels = [int(v) for v in labels.tolist()]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        return self.images[idx], self.labels[idx]

HANDWRITING_FONT_URLS: dict[str, str] = {
    "PatrickHand-Regular.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/patrickhand/PatrickHand-Regular.ttf",
    "Kalam-Regular.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/kalam/Kalam-Regular.ttf",
    "Kalam-Bold.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/kalam/Kalam-Bold.ttf",
    "IndieFlower-Regular.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/indieflower/IndieFlower-Regular.ttf",
    "ArchitectsDaughter-Regular.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/architectsdaughter/ArchitectsDaughter-Regular.ttf",
    "NanumPenScript-Regular.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/nanumpenscript/NanumPenScript-Regular.ttf",
    "GloriaHallelujah.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/gloriahallelujah/GloriaHallelujah.ttf",
    "ShortStack-Regular.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/shortstack/ShortStack-Regular.ttf",
    "ComingSoon-Regular.ttf": "https://raw.githubusercontent.com/google/fonts/main/apache/comingsoon/ComingSoon-Regular.ttf",
    "Handlee-Regular.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/handlee/Handlee-Regular.ttf",
    "Neucha.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/neucha/Neucha.ttf",
    "Mali-Regular.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/mali/Mali-Regular.ttf",
    "Mali-Medium.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/mali/Mali-Medium.ttf",
    "Pangolin-Regular.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/pangolin/Pangolin-Regular.ttf",
    "Sriracha-Regular.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/sriracha/Sriracha-Regular.ttf",
    "GochiHand-Regular.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/gochihand/GochiHand-Regular.ttf",
    "Dekko-Regular.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/dekko/Dekko-Regular.ttf",
    "Itim-Regular.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/itim/Itim-Regular.ttf",
    "Delius-Regular.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/delius/Delius-Regular.ttf",
    "Schoolbell-Regular.ttf": "https://raw.githubusercontent.com/google/fonts/main/apache/schoolbell/Schoolbell-Regular.ttf",
    "WalterTurncoat-Regular.ttf": "https://raw.githubusercontent.com/google/fonts/main/apache/walterturncoat/WalterTurncoat-Regular.ttf",
    "ReenieBeanie.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/reeniebeanie/ReenieBeanie.ttf",
    "CoveredByYourGrace.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/coveredbyyourgrace/CoveredByYourGrace.ttf",
    "Caveat-Variable.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/caveat/Caveat%5Bwght%5D.ttf",
}


def ensure_handwriting_fonts(fonts_dir: str | Path) -> list[Path]:
    """Download and cache curated open-source human handwriting fonts."""
    target_dir = Path(fonts_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    available: list[Path] = []

    for filename, url in HANDWRITING_FONT_URLS.items():
        path = target_dir / filename
        if not path.is_file():
            try:
                urllib.request.urlretrieve(url, path)
            except Exception:
                continue
        if path.is_file() and path.stat().st_size > 1024:
            available.append(path)

    if not available:
        raise RuntimeError(f"No handwriting fonts could be loaded in '{target_dir}'.")
    return sorted(available)


def _render_canonical_glyph_28x28(
    ch: str,
    font: ImageFont.FreeTypeFont,
    canvas_size: int = 28,
    target_box_size: int = 20,
) -> np.ndarray:
    """Render a single character using a human handwriting font into a canonical 28x28 array.

    Crops whitespace, preserves aspect ratio inside a 20x20 bounding box, and aligns
    by center of mass on a 28x28 canvas—matching the exact MNIST/EMNIST normalization.
    """
    high_res = 96
    img = Image.new("L", (high_res, high_res), color=0)
    draw = ImageDraw.Draw(img)
    bbox = draw.textbbox((0, 0), ch, font=font)
    bw = bbox[2] - bbox[0]
    bh = bbox[3] - bbox[1]
    if bw <= 0 or bh <= 0:
        return np.zeros((canvas_size, canvas_size), dtype=np.float32)

    draw_x = (high_res - bw) // 2 - bbox[0]
    draw_y = (high_res - bh) // 2 - bbox[1]
    draw.text((draw_x, draw_y), ch, fill=255, font=font)

    arr = np.asarray(img, dtype=np.float32) / 255.0
    fg_mask = arr > 0.08
    if not fg_mask.any():
        return np.zeros((canvas_size, canvas_size), dtype=np.float32)

    rows, cols = np.where(fg_mask)
    cropped = arr[rows.min() : rows.max() + 1, cols.min() : cols.max() + 1]
    ch_h, ch_w = cropped.shape

    scale = float(target_box_size) / float(max(ch_h, ch_w))
    new_h = max(1, min(target_box_size, int(round(ch_h * scale))))
    new_w = max(1, min(target_box_size, int(round(ch_w * scale))))

    cropped_u8 = (np.clip(cropped, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    resized_pil = Image.fromarray(cropped_u8, mode="L").resize(
        (new_w, new_h),
        Image.Resampling.BICUBIC,
    )
    resized = np.asarray(resized_pil, dtype=np.float32) / 255.0
    peak = float(resized.max())
    if peak > 1e-5:
        resized = np.clip(resized / peak, 0.0, 1.0)

    centered = _shift_by_center_of_mass(resized, canvas_size=canvas_size)
    return np.clip(centered, 0.0, 1.0)


def build_human_handwriting_corpus(
    dataset_dir: str | Path,
    samples_per_class: int = 1000,
    seed: int = 42,
) -> tuple[IntLabelTensorDataset, IntLabelTensorDataset, IntLabelTensorDataset]:
    """Build or load the cached 62-class (0–9, A–Z, a–z) Human Handwriting Corpus.

    Produces ``samples_per_class * 62`` total 28x28 grayscale images (default: 62,000)
    by rendering all 62 classes across 24 human handwriting fonts and applying
    controlled slant (shear), rotation, scale, and stroke-weight variations.

    Returns:
        Tuple ``(train_dataset, val_dataset, test_dataset)`` split 80% / 10% / 10%.
    """
    root = Path(dataset_dir)
    cache_path = root / f"human_handwriting_62_{samples_per_class}_seed{seed}.pt"

    if cache_path.is_file():
        payload = torch.load(cache_path, map_location="cpu", weights_only=False)
        return (
            IntLabelTensorDataset(payload["train_x"], payload["train_y"]),
            IntLabelTensorDataset(payload["val_x"], payload["val_y"]),
            IntLabelTensorDataset(payload["test_x"], payload["test_y"]),
        )

    fonts_dir = root / "handwriting_fonts"
    font_paths = ensure_handwriting_fonts(fonts_dir)

    loaded_fonts: list[ImageFont.FreeTypeFont] = []
    for fp in font_paths:
        try:
            loaded_fonts.append(ImageFont.truetype(str(fp), size=52))
        except Exception:
            continue

    num_fonts = len(loaded_fonts)
    vocab = EMNIST_BYCLASS_CHARS  # 62 classes: 0-9, A-Z, a-z
    num_classes = len(vocab)

    # 1. Render base glyphs: shape (num_classes, num_fonts, 1, 28, 28)
    base_glyphs = np.zeros((num_classes, num_fonts, 1, 28, 28), dtype=np.float32)
    for c_idx, ch in enumerate(vocab):
        for f_idx, font in enumerate(loaded_fonts):
            base_glyphs[c_idx, f_idx, 0] = _render_canonical_glyph_28x28(ch, font)

    base_tensor = torch.from_numpy(base_glyphs)  # (62, F, 1, 28, 28)

    # 2. Vectorized generation of `samples_per_class` variations per class
    gen = make_torch_generator(seed)
    all_images: list[torch.Tensor] = []
    all_labels: list[torch.Tensor] = []

    for c_idx in range(num_classes):
        # Uniformly cycle through all human writer fonts
        font_indices = torch.arange(samples_per_class) % num_fonts
        class_bases = base_tensor[c_idx, font_indices]  # (N, 1, 28, 28)

        # Sample gentle human handwriting affine perturbations:
        # rotation in [-8 deg, +8 deg], shear_x (slant) in [-0.16, +0.16], scale in [0.92, 1.08]
        angles = (torch.rand(samples_per_class, generator=gen) * 2.0 - 1.0) * (8.0 * np.pi / 180.0)
        shear_x = (torch.rand(samples_per_class, generator=gen) * 2.0 - 1.0) * 0.16
        scale_x = 0.92 + torch.rand(samples_per_class, generator=gen) * 0.16
        scale_y = 0.94 + torch.rand(samples_per_class, generator=gen) * 0.12
        tx = (torch.rand(samples_per_class, generator=gen) * 2.0 - 1.0) * 0.05
        ty = (torch.rand(samples_per_class, generator=gen) * 2.0 - 1.0) * 0.05

        cos_a = torch.cos(angles)
        sin_a = torch.sin(angles)

        theta = torch.zeros((samples_per_class, 2, 3), dtype=torch.float32)
        theta[:, 0, 0] = cos_a / scale_x
        theta[:, 0, 1] = -sin_a + shear_x
        theta[:, 0, 2] = tx
        theta[:, 1, 0] = sin_a
        theta[:, 1, 1] = cos_a / scale_y
        theta[:, 1, 2] = ty

        grid = F.affine_grid(theta, class_bases.size(), align_corners=False)
        warped = F.grid_sample(
            class_bases,
            grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        )

        # Subtle stroke weight variation via gamma exponent in [0.80, 1.25]
        gamma = (0.80 + torch.rand((samples_per_class, 1, 1, 1), generator=gen) * 0.45)
        warped = torch.clamp(warped, 0.0, 1.0).pow(gamma)

        # Re-normalize peak per sample to 1.0
        peaks = warped.view(samples_per_class, -1).max(dim=1).values.view(-1, 1, 1, 1)
        warped = torch.where(peaks > 0.1, warped / peaks.clamp(min=1e-5), warped)
        warped = torch.clamp(warped, 0.0, 1.0)

        all_images.append(warped)
        all_labels.append(torch.full((samples_per_class,), c_idx, dtype=torch.long))

    # Split 80% train, 10% val, 10% test stratified across all 62 classes
    n_train = int(samples_per_class * 0.80)
    n_val = int(samples_per_class * 0.10)

    train_x = torch.cat([imgs[:n_train] for imgs in all_images], dim=0)
    train_y = torch.cat([lbls[:n_train] for lbls in all_labels], dim=0)

    val_x = torch.cat([imgs[n_train : n_train + n_val] for imgs in all_images], dim=0)
    val_y = torch.cat([lbls[n_train : n_train + n_val] for lbls in all_labels], dim=0)

    test_x = torch.cat([imgs[n_train + n_val :] for imgs in all_images], dim=0)
    test_y = torch.cat([lbls[n_train + n_val :] for lbls in all_labels], dim=0)

    torch.save(
        {
            "train_x": train_x,
            "train_y": train_y,
            "val_x": val_x,
            "val_y": val_y,
            "test_x": test_x,
            "test_y": test_y,
        },
        cache_path,
    )

    return (
        IntLabelTensorDataset(train_x, train_y),
        IntLabelTensorDataset(val_x, val_y),
        IntLabelTensorDataset(test_x, test_y),
    )
