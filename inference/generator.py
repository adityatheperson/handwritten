"""Reusable inference class for conditional digit generation, multi-digit sequence
synthesis, and latent space exploration.

Example APIs:
    generator = DigitGenerator(checkpoint_path)
    images = generator.generate(digit=7, count=16, temperature=1.0, seed=42)
    seq_img = generator.generate_sequence(text="2026", spacing=4, temperature=1.0, seed=42)
    interp = generator.interpolate(digit=5, steps=10, seed_start=42, seed_end=100)
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch
from PIL import Image

from config import CVAEConfig
from models.cvae import ConditionalVAE
from models.decoder import CVAEDecoder
from utils.charmap import char_to_index, is_merged_lowercase
from utils.checkpoint import load_checkpoint
from utils.device import get_device
from utils.seed import make_torch_generator
from utils.visualization import (
    make_image_grid,
    save_image_grid,
    sharpen_stroke_tensor,
    tensor_to_pil,
    upscale_and_sharpen_pil,
)


class GeneratedDigits(list[Image.Image]):
    """A list of generated ``PIL.Image.Image`` instances enriched with tensor and export helpers.

    Because ``GeneratedDigits`` subclasses ``list[Image.Image]``, it can be indexed,
    iterated over, and passed directly to UI galleries, while also exposing:
    - ``.tensors``: ``torch.Tensor`` of shape ``(N, 1, 28, 28)``
    - ``.latents``: ``torch.Tensor`` of shape ``(N, latent_dim)``
    - ``.labels``: ``torch.Tensor`` of shape ``(N,)``
    - ``.to_grid(...)`` / ``.save_grid(...)`` / ``.save_individual(...)``
    """

    def __init__(
        self,
        pil_images: Sequence[Image.Image],
        tensors: torch.Tensor,
        latents: torch.Tensor,
        labels: torch.Tensor,
    ) -> None:
        super().__init__(pil_images)
        self.tensors = tensors.detach().cpu()
        self.latents = latents.detach().cpu()
        self.labels = labels.detach().cpu()

    @property
    def images(self) -> list[Image.Image]:
        """Return the generated images as a standard Python list."""
        return list(self)

    def to_grid(
        self,
        nrow: int | None = None,
        padding: int = 2,
        pad_value: int = 40,
        scale: int = 1,
    ) -> Image.Image:
        """Assemble all generated images into a single grid ``PIL.Image``."""
        return make_image_grid(
            self,
            nrow=nrow,
            padding=padding,
            pad_value=pad_value,
            scale=scale,
        )

    def save_grid(
        self,
        output_path: str | Path,
        nrow: int | None = None,
        padding: int = 2,
        pad_value: int = 40,
        scale: int = 1,
    ) -> Path:
        """Export the complete generated collection as a single PNG grid."""
        return save_image_grid(
            self,
            output_path=output_path,
            nrow=nrow,
            padding=padding,
            pad_value=pad_value,
            scale=scale,
        )

    def save_individual(
        self,
        output_dir: str | Path,
        prefix: str = "digit",
        scale: int = 1,
    ) -> list[Path]:
        """Export each generated digit variation as an individual PNG file."""
        target_dir = Path(output_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        saved_paths: list[Path] = []

        for idx, img in enumerate(self):
            lbl = int(self.labels[idx].item()) if idx < len(self.labels) else 0
            out_img = img
            if scale > 1:
                out_img = upscale_and_sharpen_pil(
                    img,
                    (img.width * scale, img.height * scale),
                )
            file_path = target_dir / f"{prefix}_{lbl}_{idx:03d}.png"
            out_img.save(file_path, format="PNG")
            saved_paths.append(file_path)

        return saved_paths


class DigitGenerator:
    """Inference interface for conditional handwritten digit generation using the CVAE decoder."""

    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        model: ConditionalVAE | None = None,
        decoder: CVAEDecoder | None = None,
        device: str | torch.device = "auto",
    ) -> None:
        self.device = get_device(device)
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path is not None else None

        if decoder is not None:
            self.decoder = decoder.to(self.device)
            self.model = model.to(self.device) if model is not None else None
        elif model is not None:
            self.model = model.to(self.device)
            self.decoder = self.model.decoder
        else:
            target_path = (
                self.checkpoint_path
                if self.checkpoint_path is not None
                else CVAEConfig().checkpoint_path
            )
            self.checkpoint_path = target_path
            ckpt = load_checkpoint(target_path, device=self.device)
            cfg_dict = ckpt.get("config", {})
            cvae = ConditionalVAE(
                in_channels=int(cfg_dict.get("in_channels", 1)),
                image_size=int(cfg_dict.get("image_size", 28)),
                num_classes=int(cfg_dict.get("num_classes", 10)),
                conv1_channels=int(cfg_dict.get("conv1_channels", 32)),
                conv2_channels=int(cfg_dict.get("conv2_channels", 64)),
                hidden_dim=int(cfg_dict.get("hidden_dim", 256)),
                latent_dim=int(cfg_dict.get("latent_dim", 32)),
            ).to(self.device)
            cvae.load_state_dict(ckpt["model_state_dict"])
            self.model = cvae
            self.decoder = cvae.decoder

        self.decoder.eval()
        if self.model is not None:
            self.model.eval()

        self.latent_dim = self.decoder.latent_dim
        self.num_classes = self.decoder.num_classes
        self.image_size = self.decoder.image_size

    def _validate_digit(self, digit: int | str) -> int:
        """Validate and resolve a class index or character ('0'-'9', 'A'-'Z', 'a'-'z')."""
        if isinstance(digit, bool):
            raise ValueError(
                f"Digit must be an integer between 0 and {self.num_classes - 1}, got {digit!r}."
            )
        if isinstance(digit, str):
            return char_to_index(digit, num_classes=self.num_classes)
        if not isinstance(digit, (int, np.integer)):
            raise ValueError(
                f"Digit must be an integer between 0 and {self.num_classes - 1}, got {digit!r}."
            )
        val = int(digit)
        if val < 0 or val >= self.num_classes:
            raise ValueError(
                f"Digit must be between 0 and {self.num_classes - 1}, got {val}."
            )
        return val

    @staticmethod
    def _validate_temperature(temperature: float) -> float:
        """Validate that ``temperature`` is a finite positive number."""
        if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
            raise ValueError(f"Temperature must be a positive number, got {temperature!r}.")
        temp = float(temperature)
        if math.isnan(temp) or math.isinf(temp) or temp <= 0.0:
            raise ValueError(f"Temperature must be finite and > 0, got {temperature}.")
        return temp

    def encode_style(
        self,
        image_tensor: torch.Tensor,
        digit: int,
    ) -> torch.Tensor:
        """Extract the latent mean vector ``mu`` from a preprocessed 28x28 digit tensor.

        Requires that ``DigitGenerator`` was initialized with the full ``ConditionalVAE``
        (not decoder-only).

        Args:
            image_tensor: Normalized tensor of shape ``(1, 1, 28, 28)`` or ``(1, 28, 28)``.
            digit: Class label in ``[0, 9]``.

        Returns:
            1D latent style vector ``mu`` of shape ``(latent_dim,)`` on CPU.
        """
        if self.model is None:
            raise RuntimeError("Style encoding requires the full CVAE model (with encoder).")
        validated_digit = self._validate_digit(digit)
        tensor = image_tensor.detach().float()
        if tensor.ndim == 2:
            tensor = tensor.unsqueeze(0).unsqueeze(0)
        elif tensor.ndim == 3:
            tensor = tensor.unsqueeze(0)

        label_tensor = torch.tensor([validated_digit], dtype=torch.long, device=self.device)
        self.model.eval()
        with torch.inference_mode():
            mu, _ = self.model.encode(tensor.to(self.device), label_tensor)
        return mu[0].detach().cpu()

    def sample_latents(
        self,
        count: int,
        temperature: float = 1.0,
        seed: int | None = None,
        style_consistency: float = 0.0,
        base_z: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Sample ``count`` latent vectors from ``N(0, I)`` scaled by ``temperature``.

        When ``style_consistency > 0`` (or ``base_z`` is provided), samples are anchored
        to a shared writer latent vector ``z_writer`` using a variance-preserving blend:
            z_i = alpha * z_writer + sqrt(1 - alpha^2) * eps_i
        so all generated digits share a coherent handwriting style while retaining
        natural per-character hand micro-variation.
        """
        if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
            raise ValueError(f"Count must be a positive integer, got {count!r}.")
        temp = self._validate_temperature(temperature)
        if style_consistency < 0.0 or style_consistency > 1.0:
            raise ValueError(
                f"style_consistency must be between 0.0 and 1.0, got {style_consistency}."
            )

        gen = make_torch_generator(seed)
        alpha = float(style_consistency)

        if alpha <= 0.0 and base_z is None:
            return (
                torch.randn((count, self.latent_dim), generator=gen, dtype=torch.float32)
                * temp
            )

        if base_z is not None:
            z_writer = base_z.detach().cpu().float().view(1, -1)
            if z_writer.shape[1] != self.latent_dim:
                raise ValueError(
                    f"base_z must have {self.latent_dim} dimensions, got {z_writer.shape[1]}."
                )
        else:
            z_writer = (
                torch.randn((1, self.latent_dim), generator=gen, dtype=torch.float32)
                * temp
            )

        if alpha >= 1.0:
            return z_writer.repeat(count, 1)

        eps = (
            torch.randn((count, self.latent_dim), generator=gen, dtype=torch.float32)
            * temp
        )
        noise_scale = math.sqrt(max(0.0, 1.0 - alpha * alpha))
        return alpha * z_writer + noise_scale * eps

    def decode_latents(
        self,
        z: torch.Tensor,
        labels: torch.Tensor | int | str,
        sharpen_strength: float = 1.0,
    ) -> GeneratedDigits:
        """Decode explicit latent vectors ``z`` conditioned on ``labels`` using only the decoder."""
        if z.ndim == 1:
            z = z.unsqueeze(0)
        if z.ndim != 2 or z.shape[1] != self.latent_dim:
            raise ValueError(
                f"Expected latent tensor of shape (N, {self.latent_dim}), got {tuple(z.shape)}."
            )

        count = int(z.shape[0])
        if isinstance(labels, (int, np.integer, str)) and not isinstance(labels, bool):
            validated = self._validate_digit(labels)
            label_tensor = torch.full((count,), validated, dtype=torch.long)
        elif isinstance(labels, torch.Tensor):
            label_tensor = labels.detach().cpu().long()
            if label_tensor.ndim == 0:
                label_tensor = label_tensor.unsqueeze(0).repeat(count)
            if label_tensor.shape[0] != count:
                raise ValueError(
                    f"Label count ({label_tensor.shape[0]}) does not match latent count ({count})."
                )
            for item in label_tensor.tolist():
                self._validate_digit(int(item))
        else:
            raise ValueError(f"Unsupported labels type: {type(labels).__name__}.")

        self.decoder.eval()
        with torch.inference_mode():
            out_tensors = (
                self.decoder(z.to(self.device), label_tensor.to(self.device))
                .detach()
                .cpu()
            )
            if sharpen_strength > 0.0:
                out_tensors = sharpen_stroke_tensor(
                    out_tensors,
                    strength=float(sharpen_strength),
                )

        pil_images = [tensor_to_pil(out_tensors[i]) for i in range(count)]
        return GeneratedDigits(
            pil_images=pil_images,
            tensors=out_tensors,
            latents=z.detach().cpu(),
            labels=label_tensor,
        )

    def generate(
        self,
        digit: int | str,
        count: int = 16,
        temperature: float = 1.0,
        seed: int | None = None,
        style_consistency: float = 0.0,
        base_z: torch.Tensor | None = None,
        sharpen_strength: float = 1.0,
    ) -> GeneratedDigits:
        """Generate ``count`` handwritten variations of a single character or digit.

        Generation requires only the trained CVAE decoder, the requested label,
        and sampled latent vectors ``z ~ N(0, temperature^2 I)``.

        Args:
            digit: Target integer index or character symbol ('0'–'9', 'A'–'Z', 'a'–'z').
            count: Number of unique variations to generate.
            temperature: Latent sampling scale factor controlling diversity vs. typicality.
            seed: Optional non-negative integer seed for reproducible sampling.
            style_consistency: Optional writer consistency factor in ``[0.0, 1.0]`` when
                anchoring variations around a base writer latent vector.
            base_z: Optional reference latent vector (e.g. encoded from a user's drawing).
            sharpen_strength: Strength of the unsharp-mask + sigmoid ink sharpening filter.

        Returns:
            ``GeneratedDigits`` (a ``list[PIL.Image.Image]`` with ``.tensors``, ``.latents``,
            ``.save_grid()``, and ``.save_individual()`` methods).
        """
        validated_digit = self._validate_digit(digit)
        if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
            raise ValueError(f"count must be a positive integer, got {count!r}.")

        z = self.sample_latents(
            count=count,
            temperature=temperature,
            seed=seed,
            style_consistency=style_consistency,
            base_z=base_z,
        )
        return self.decode_latents(
            z=z,
            labels=validated_digit,
            sharpen_strength=sharpen_strength,
        )

    def generate_sequence(
        self,
        text: str,
        spacing: int = 4,
        temperature: float = 1.0,
        seed: int | None = None,
        shared_latent: bool = False,
        style_consistency: float | None = None,
        base_z: torch.Tensor | None = None,
        output_height: int = 28,
        space_width: int = 14,
        max_rotation_deg: float = 0.0,
        max_vertical_shift: int = 0,
        scale_jitter: float = 0.0,
        spacing_jitter: int = 0,
        output_path: str | Path | None = None,
    ) -> Image.Image:
        """Generate a horizontal handwritten sequence from a string of digits and spaces.

        Supports coherent writer style across sequential characters via variance-preserving
        latent anchoring:
            z_i = alpha * z_writer + sqrt(1 - alpha^2) * eps_i
        where ``alpha = style_consistency`` in ``[0.0, 1.0]``:
        - ``alpha = 1.0`` (or ``shared_latent=True``): Reuses the exact same latent vector
          across all digits.
        - ``0 < alpha < 1.0`` (default ``0.85`` when ``style_consistency`` is omitted and
          ``shared_latent=False``): Keeps all digits anchored to the same writer's style
          while adding natural per-digit hand variation so repeated digits look written
          by the same person rather than copy-pasted.
        - ``alpha = 0.0``: Samples completely independent latent vectors for each digit.

        Args:
            text: String containing digits ('0'–'9') and optional spaces (' ').
                Leading zeros (e.g., ``"007"``) are preserved.
            spacing: Horizontal pixel gap between adjacent characters.
            temperature: Latent sampling temperature (> 0).
            seed: Optional random seed for reproducibility.
            shared_latent: If True, forces ``style_consistency = 1.0`` unless overridden.
            style_consistency: Coherent writer consistency in ``[0.0, 1.0]``. Defaults to
                ``1.0`` if ``shared_latent=True``, else ``0.85``.
            base_z: Optional explicit writer latent vector ``(latent_dim,)``.
            output_height: Target height in pixels for the rendered sequence image.
            space_width: Pixel width inserted for whitespace ``' '`` characters.
            max_rotation_deg: Optional maximum random rotation in degrees ``[-r, +r]``.
            max_vertical_shift: Optional maximum vertical baseline jitter in pixels.
            scale_jitter: Optional relative scale jitter in ``[0.0, 0.35]``.
            spacing_jitter: Optional per-character horizontal spacing jitter in pixels.
            output_path: Optional file path to save the generated sequence as a PNG.

        Returns:
            Combined grayscale ``PIL.Image.Image``.
        """
        if not isinstance(text, str):
            raise ValueError(f"Sequence text must be a string, got {type(text).__name__}.")
        if len(text) == 0 or len(text.strip()) == 0:
            raise ValueError("Sequence text must contain at least one digit.")

        if self.num_classes <= 10:
            invalid_chars = [ch for ch in text if not (ch.isdigit() or ch == " ")]
            if invalid_chars:
                raise ValueError(
                    f"Sequence text may only contain digits (0–9) and spaces; found invalid characters: {invalid_chars!r}."
                )
            char_indices = [i for i, ch in enumerate(text) if ch.isdigit()]
        else:
            invalid_chars = [ch for ch in text if not (ch.isalnum() or ch == " ")]
            if invalid_chars:
                raise ValueError(
                    f"Sequence text may only contain letters (A–Z, a–z), digits (0–9), and spaces; found invalid characters: {invalid_chars!r}."
                )
            char_indices = [i for i, ch in enumerate(text) if ch.isalnum()]

        if spacing < -10 or spacing > 100:
            raise ValueError(f"spacing must be between -10 and 100 pixels, got {spacing}.")
        if output_height < 14 or output_height > 512:
            raise ValueError(f"output_height must be between 14 and 512, got {output_height}.")
        if max_rotation_deg < 0.0 or max_rotation_deg > 45.0:
            raise ValueError(f"max_rotation_deg must be in [0, 45], got {max_rotation_deg}.")
        if max_vertical_shift < 0 or max_vertical_shift > 12:
            raise ValueError(f"max_vertical_shift must be in [0, 12], got {max_vertical_shift}.")
        if scale_jitter < 0.0 or scale_jitter > 0.4:
            raise ValueError(f"scale_jitter must be in [0.0, 0.4], got {scale_jitter}.")
        if spacing_jitter < 0 or spacing_jitter > 10:
            raise ValueError(f"spacing_jitter must be in [0, 10], got {spacing_jitter}.")

        temp = self._validate_temperature(temperature)
        rng = np.random.default_rng(seed if seed is not None else None)

        if not char_indices:
            raise ValueError("Sequence text must contain at least one character or digit.")

        if style_consistency is not None:
            resolved_consistency = float(style_consistency)
        else:
            resolved_consistency = 1.0 if shared_latent else 0.85

        num_chars = len(char_indices)
        latents = self.sample_latents(
            count=num_chars,
            temperature=temp,
            seed=seed,
            style_consistency=resolved_consistency,
            base_z=base_z,
        )

        digit_labels = torch.tensor(
            [char_to_index(text[i], num_classes=self.num_classes) for i in char_indices],
            dtype=torch.long,
        )
        generated_digits = self.decode_latents(z=latents, labels=digit_labels)

        # Compute unclipped canvas vertical margin for rotation, scaling, and vertical shift
        base_size = self.image_size
        extra_rot_margin = int(math.ceil(base_size * 0.35)) if max_rotation_deg > 0 else 0
        extra_scale_margin = int(math.ceil(base_size * scale_jitter)) if scale_jitter > 0 else 0
        vertical_margin = max(2, extra_rot_margin + extra_scale_margin + max_vertical_shift + 2)
        canvas_h = base_size + 2 * vertical_margin

        # Sample a sequence-wide writer slant and scale bias so geometric traits also stay coherent
        writer_angle_bias = (
            float(rng.uniform(-max_rotation_deg, max_rotation_deg))
            if max_rotation_deg > 0.0
            else 0.0
        )
        writer_scale_bias = (
            float(rng.uniform(1.0 - scale_jitter, 1.0 + scale_jitter))
            if scale_jitter > 0.0
            else 1.0
        )
        coherence = resolved_consistency

        # Prepare each character tile (unclipped) and its horizontal advance
        tiles: list[tuple[np.ndarray, int]] = []
        digit_cursor = 0

        for ch in text:
            if ch == " ":
                space_tile = np.zeros((canvas_h, max(1, space_width)), dtype=np.float32)
                tiles.append((space_tile, spacing))
                continue

            pil_digit = generated_digits[digit_cursor]
            digit_cursor += 1

            # For lowercase letters merged with uppercase in EMNIST Balanced (e.g., c, o, s, w),
            # scale down to lowercase x-height (~78%) aligned near the bottom baseline.
            if is_merged_lowercase(ch, self.num_classes):
                lc_size = max(14, int(round(base_size * 0.78)))
                lc_resized = pil_digit.resize((lc_size, lc_size), Image.Resampling.BILINEAR)
                lc_canvas = Image.new("L", (base_size, base_size), color=0)
                lc_left = (base_size - lc_size) // 2
                lc_top = base_size - lc_size - 2
                lc_canvas.paste(lc_resized, (lc_left, max(0, lc_top)))
                pil_digit = lc_canvas

            # Place 28x28 digit on padded square tile before geometric perturbation to prevent clipping
            pad_margin = vertical_margin
            padded_size = base_size + 2 * pad_margin
            padded_pil = Image.new("L", (padded_size, padded_size), color=0)
            padded_pil.paste(pil_digit, (pad_margin, pad_margin))

            # Optional subtle scale jitter (blending writer-wide scale with per-digit micro-jitter)
            if scale_jitter > 0.0:
                local_scale = float(rng.uniform(1.0 - scale_jitter, 1.0 + scale_jitter))
                factor = coherence * writer_scale_bias + (1.0 - coherence) * local_scale
                scaled_dim = max(8, int(round(padded_size * factor)))
                resized = padded_pil.resize((scaled_dim, scaled_dim), Image.Resampling.BILINEAR)
                recentered = Image.new("L", (padded_size, padded_size), color=0)
                offset = (padded_size - scaled_dim) // 2
                recentered.paste(resized, (offset, offset))
                padded_pil = recentered

            # Optional subtle rotation (blending writer-wide slant with per-digit micro-jitter)
            if max_rotation_deg > 0.0:
                local_angle = float(rng.uniform(-max_rotation_deg, max_rotation_deg))
                angle = coherence * writer_angle_bias + (1.0 - coherence) * local_angle
                padded_pil = padded_pil.rotate(
                    angle,
                    resample=Image.Resampling.BILINEAR,
                    expand=False,
                    fillcolor=0,
                )

            tile_arr = np.asarray(padded_pil, dtype=np.float32) / 255.0

            # Optional vertical shift within the safe vertical margin
            if max_vertical_shift > 0:
                v_shift = int(rng.integers(-max_vertical_shift, max_vertical_shift + 1))
                if v_shift != 0:
                    shifted = np.zeros_like(tile_arr)
                    if v_shift > 0:
                        shifted[v_shift:, :] = tile_arr[:-v_shift, :]
                    else:
                        shifted[:v_shift, :] = tile_arr[-v_shift:, :]
                    tile_arr = shifted

            # Trim horizontal empty padding outside the safe digit box while keeping full stroke width
            fg_cols = np.where(tile_arr.max(axis=0) > 0.04)[0]
            if fg_cols.size > 0:
                c_left = max(0, int(fg_cols.min()) - 2)
                c_right = min(padded_size, int(fg_cols.max()) + 3)
            else:
                c_left = pad_margin
                c_right = pad_margin + base_size

            cropped_tile = tile_arr[:, c_left:c_right]
            char_gap = spacing
            if spacing_jitter > 0:
                char_gap += int(rng.integers(-spacing_jitter, spacing_jitter + 1))
            tiles.append((cropped_tile, char_gap))

        # Calculate total canvas width avoiding any clipping on negative spacing (kerning)
        outer_pad = 6
        x_positions: list[int] = []
        cursor_x = outer_pad
        max_x = outer_pad

        for idx, (tile, gap) in enumerate(tiles):
            tile_w = tile.shape[1]
            x_positions.append(cursor_x)
            max_x = max(max_x, cursor_x + tile_w)
            if idx < len(tiles) - 1:
                cursor_x = max(outer_pad, cursor_x + tile_w + gap)

        total_w = max_x + outer_pad
        sequence_canvas = np.zeros((canvas_h, total_w), dtype=np.float32)

        for (tile, _), x_pos in zip(tiles, x_positions):
            tile_w = tile.shape[1]
            region = sequence_canvas[:, x_pos : x_pos + tile_w]
            # Use maximum-intensity blending so overlapping kerning never erases adjacent strokes
            sequence_canvas[:, x_pos : x_pos + tile_w] = np.maximum(region, tile)

        seq_uint8 = (np.clip(sequence_canvas, 0.0, 1.0) * 255.0).round().astype(np.uint8)
        seq_pil = Image.fromarray(seq_uint8, mode="L")

        if output_height != seq_pil.height:
            aspect = seq_pil.width / max(1, seq_pil.height)
            target_w = max(1, int(round(output_height * aspect)))
            seq_pil = upscale_and_sharpen_pil(seq_pil, (target_w, output_height))

        if output_path is not None:
            out_p = Path(output_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            seq_pil.save(out_p, format="PNG")

        return seq_pil

    def interpolate(
        self,
        digit: int,
        steps: int = 10,
        seed_start: int = 42,
        seed_end: int = 100,
        z_start: torch.Tensor | None = None,
        z_end: torch.Tensor | None = None,
        temperature: float = 1.0,
    ) -> GeneratedDigits:
        """Linearly interpolate between two latent representations for a fixed digit label.

        Mathematical formulation:
            z_t = (1 - t) * z_start + t * z_end,   for t in linspace(0, 1, steps)

        Args:
            digit: Constant digit label in ``[0, 9]``.
            steps: Number of interpolation frames (>= 2).
            seed_start: Random seed for sampling ``z_start`` when ``z_start`` is not provided.
            seed_end: Random seed for sampling ``z_end`` when ``z_end`` is not provided.
            z_start: Optional explicit starting latent vector of shape ``(latent_dim,)``.
            z_end: Optional explicit ending latent vector of shape ``(latent_dim,)``.
            temperature: Sampling temperature applied to seeded endpoints.

        Returns:
            ``GeneratedDigits`` ordered from ``t=0.0`` to ``t=1.0``.
        """
        validated_digit = self._validate_digit(digit)
        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 2:
            raise ValueError(f"steps must be an integer >= 2, got {steps!r}.")

        if z_start is None:
            z_start_vec = self.sample_latents(
                count=1, temperature=temperature, seed=seed_start
            )[0]
        else:
            z_start_vec = z_start.detach().cpu().float().view(-1)
            if z_start_vec.numel() != self.latent_dim:
                raise ValueError(
                    f"z_start must have {self.latent_dim} dimensions, got {z_start_vec.numel()}."
                )

        if z_end is None:
            z_end_vec = self.sample_latents(
                count=1, temperature=temperature, seed=seed_end
            )[0]
        else:
            z_end_vec = z_end.detach().cpu().float().view(-1)
            if z_end_vec.numel() != self.latent_dim:
                raise ValueError(
                    f"z_end must have {self.latent_dim} dimensions, got {z_end_vec.numel()}."
                )

        weights = torch.linspace(0.0, 1.0, steps, dtype=torch.float32).unsqueeze(1)
        z_interp = (1.0 - weights) * z_start_vec.unsqueeze(0) + weights * z_end_vec.unsqueeze(0)
        return self.decode_latents(z=z_interp, labels=validated_digit)

    def traverse_dimension(
        self,
        digit: int,
        dim_index: int,
        min_val: float = -3.0,
        max_val: float = 3.0,
        steps: int = 9,
        base_seed: int | None = 42,
        base_z: torch.Tensor | None = None,
    ) -> GeneratedDigits:
        """Sweep a single latent dimension from ``min_val`` to ``max_val`` while keeping others constant.

        Args:
            digit: Digit label in ``[0, 9]``.
            dim_index: Index of the latent dimension to vary ``[0, latent_dim - 1]``.
            min_val: Minimum value for ``z[dim_index]``.
            max_val: Maximum value for ``z[dim_index]``.
            steps: Number of traversal steps (>= 2).
            base_seed: Optional seed used to sample the baseline latent vector.
            base_z: Optional explicit baseline latent vector of shape ``(latent_dim,)``.

        Returns:
            ``GeneratedDigits`` across the swept dimension values.
        """
        validated_digit = self._validate_digit(digit)
        if (
            isinstance(dim_index, bool)
            or not isinstance(dim_index, int)
            or dim_index < 0
            or dim_index >= self.latent_dim
        ):
            raise ValueError(
                f"dim_index must be in [0, {self.latent_dim - 1}], got {dim_index!r}."
            )
        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 2:
            raise ValueError(f"steps must be an integer >= 2, got {steps!r}.")

        if base_z is not None:
            z0 = base_z.detach().cpu().float().view(-1).clone()
            if z0.numel() != self.latent_dim:
                raise ValueError(
                    f"base_z must have {self.latent_dim} elements, got {z0.numel()}."
                )
        elif base_seed is not None:
            z0 = self.sample_latents(count=1, temperature=1.0, seed=base_seed)[0]
        else:
            z0 = torch.zeros(self.latent_dim, dtype=torch.float32)

        sweep_values = torch.linspace(float(min_val), float(max_val), steps, dtype=torch.float32)
        z_batch = z0.unsqueeze(0).repeat(steps, 1)
        z_batch[:, dim_index] = sweep_values
        return self.decode_latents(z=z_batch, labels=validated_digit)

    def modify_latent_dimensions(
        self,
        digit: int,
        dimension_overrides: Mapping[int, float] | Sequence[float],
        base_seed: int | None = 42,
        base_z: torch.Tensor | None = None,
    ) -> GeneratedDigits:
        """Generate a digit after overriding specific latent dimensions on a baseline latent vector.

        Args:
            digit: Digit label in ``[0, 9]``.
            dimension_overrides: Either a dict ``{dim_idx: value}`` or a sequence of overrides
                for the leading ``k`` dimensions.
            base_seed: Seed used to generate the baseline latent vector if ``base_z`` is None.
            base_z: Optional explicit baseline vector of shape ``(latent_dim,)``.

        Returns:
            Single-element ``GeneratedDigits`` with the modified image and latent vector.
        """
        validated_digit = self._validate_digit(digit)
        if base_z is not None:
            z_mod = base_z.detach().cpu().float().view(-1).clone()
            if z_mod.numel() != self.latent_dim:
                raise ValueError(
                    f"base_z must have {self.latent_dim} elements, got {z_mod.numel()}."
                )
        elif base_seed is not None:
            z_mod = self.sample_latents(count=1, temperature=1.0, seed=base_seed)[0].clone()
        else:
            z_mod = torch.zeros(self.latent_dim, dtype=torch.float32)

        if isinstance(dimension_overrides, Mapping):
            for idx, val in dimension_overrides.items():
                if idx < 0 or idx >= self.latent_dim:
                    raise ValueError(
                        f"Latent dimension index {idx} out of range [0, {self.latent_dim - 1}]."
                    )
                z_mod[int(idx)] = float(val)
        else:
            if len(dimension_overrides) > self.latent_dim:
                raise ValueError(
                    f"Received {len(dimension_overrides)} overrides for latent_dim={self.latent_dim}."
                )
            for idx, val in enumerate(dimension_overrides):
                z_mod[idx] = float(val)

        return self.decode_latents(z=z_mod.unsqueeze(0), labels=validated_digit)
