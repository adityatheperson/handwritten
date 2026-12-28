"""Interactive Gradio Blocks web application for bidirectional handwritten digit
recognition, conditional generation, recognition-to-generation pipeline, and
latent space exploration.

Launch command:
    python app.py
"""

from __future__ import annotations

import argparse
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import gradio as gr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from config import ClassifierConfig, CVAEConfig, PathConfig
from inference.generator import DigitGenerator
from inference.pipeline import HandwritingPipeline
from inference.recognizer import DigitRecognizer
from utils.charmap import EMNIST_BYCLASS_CHARS, char_to_index, index_to_char
from utils.device import get_device, get_device_description
from utils.visualization import upscale_and_sharpen_pil

CUSTOM_CSS = """
.app-header {
    border-bottom: 1px solid rgba(128, 128, 128, 0.2);
    padding-bottom: 0.75rem;
    margin-bottom: 1rem;
}
.prediction-card {
    border: 1px solid rgba(128, 128, 128, 0.25);
    border-radius: 8px;
    padding: 1.25rem;
    text-align: center;
}
.prediction-digit {
    font-size: 4.5rem;
    font-weight: 700;
    line-height: 1.1;
    margin: 0.25rem 0;
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
}
.prediction-confidence {
    font-size: 1.1rem;
    opacity: 0.85;
}
"""


class ModelRegistry:
    """Lazy-loading manager for CNN classifier and CVAE generator checkpoints.

    Loads trained weights on demand and raises clear, actionable messages if
    checkpoints have not been trained yet.
    """

    def __init__(
        self,
        classifier_checkpoint: Path | None = None,
        cvae_checkpoint: Path | None = None,
        device: str = "auto",
    ) -> None:
        self.classifier_path = classifier_checkpoint or ClassifierConfig().checkpoint_path
        self.cvae_path = cvae_checkpoint or CVAEConfig().checkpoint_path
        self.device_str = device
        self._recognizer: DigitRecognizer | None = None
        self._generator: DigitGenerator | None = None
        self._recognizer_mtime: float | None = None
        self._generator_mtime: float | None = None

    def get_recognizer(self) -> DigitRecognizer:
        """Return a loaded ``DigitRecognizer`` or raise ``gr.Error`` if untrained."""
        if not self.classifier_path.is_file():
            raise gr.Error(
                f"CNN Classifier checkpoint not found at '{self.classifier_path}'. "
                "Please train the classifier first with: python -m training.train_classifier"
            )
        mtime = self.classifier_path.stat().st_mtime
        if self._recognizer is None or self._recognizer_mtime != mtime:
            self._recognizer = DigitRecognizer(
                checkpoint_path=self.classifier_path,
                device=self.device_str,
            )
            self._recognizer_mtime = mtime
        return self._recognizer

    def get_generator(self) -> DigitGenerator:
        """Return a loaded ``DigitGenerator`` or raise ``gr.Error`` if untrained."""
        if not self.cvae_path.is_file():
            raise gr.Error(
                f"CVAE Generator checkpoint not found at '{self.cvae_path}'. "
                "Please train the generator first with: python -m training.train_generator"
            )
        mtime = self.cvae_path.stat().st_mtime
        if self._generator is None or self._generator_mtime != mtime:
            self._generator = DigitGenerator(
                checkpoint_path=self.cvae_path,
                device=self.device_str,
            )
            self._generator_mtime = mtime
        return self._generator

    def get_pipeline(self) -> HandwritingPipeline:
        """Return a connected ``HandwritingPipeline`` backed by both trained checkpoints."""
        return HandwritingPipeline(
            recognizer=self.get_recognizer(),
            generator=self.get_generator(),
        )

    def status_markdown(self) -> str:
        """Return a concise status string indicating device and checkpoint availability."""
        device = get_device(self.device_str)
        clf_ok = "Ready" if self.classifier_path.is_file() else "Missing (`python -m training.train_classifier`)"
        cvae_ok = "Ready" if self.cvae_path.is_file() else "Missing (`python -m training.train_generator`)"
        return (
            f"**Compute Device:** `{get_device_description(device)}` &nbsp;|&nbsp; "
            f"**CNN Classifier:** {clf_ok} &nbsp;|&nbsp; "
            f"**CVAE Generator:** {cvae_ok}"
        )


def _render_probability_bar_chart(probabilities: list[float], predicted_digit: int) -> Image.Image:
    """Render a clean horizontal bar chart of the top-10 softmax class probabilities."""
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    num_classes = len(probabilities)

    if num_classes <= 10:
        indices = list(range(num_classes))
    else:
        sorted_indices = sorted(range(num_classes), key=lambda i: probabilities[i], reverse=True)
        indices = sorted_indices[:10]

    pcts = [probabilities[i] * 100.0 for i in indices]
    colors = ["#2563eb" if i == predicted_digit else "#94a3b8" for i in indices]
    labels = [f"'{index_to_char(i, num_classes)}' (cls {i})" for i in indices]

    y_pos = np.arange(len(indices))
    bars = ax.barh(y_pos, pcts, color=colors, height=0.68)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0.0, 108.0)
    ax.set_xlabel("Probability (%)", fontsize=9)
    title_str = (
        "10-Class Softmax Probability Distribution"
        if num_classes <= 10
        else f"Top-10 Softmax Probabilities (out of {num_classes} classes)"
    )
    ax.set_title(title_str, fontsize=10, fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.35)

    for bar, pct in zip(bars, pcts):
        ax.text(
            min(pct + 1.5, 101.0),
            bar.get_y() + bar.get_height() / 2.0,
            f"{pct:.2f}%",
            va="center",
            ha="left",
            fontsize=8,
        )

    fig.tight_layout()
    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba())
    pil_chart = Image.fromarray(rgba).convert("RGB")
    plt.close(fig)
    return pil_chart


def _parse_optional_seed(seed_input: float | int | str | None) -> int | None:
    """Convert an optional UI seed field into a validated non-negative integer or None."""
    if seed_input is None or seed_input == "":
        return None
    try:
        val = int(float(seed_input))
    except (TypeError, ValueError) as exc:
        raise gr.Error(f"Random seed must be a non-negative integer, got {seed_input!r}.") from exc
    if val < 0:
        return None
    return val


def _has_valid_canvas_content(canvas_input: Any) -> bool:
    """Return True if a Gradio Sketchpad value contains a non-None image."""
    if canvas_input is None:
        return False
    if isinstance(canvas_input, dict):
        return any(
            canvas_input.get(k) is not None for k in ("composite", "background")
        ) or bool(canvas_input.get("layers"))
    return True


def _select_active_image(canvas_input: Any, uploaded_input: Any, cached_canvas: Any = None) -> tuple[Any, Any]:
    """Prioritize an uploaded image when present; otherwise extract from the drawing canvas (or cached canvas)."""
    new_cache = canvas_input if _has_valid_canvas_content(canvas_input) else cached_canvas
    if uploaded_input is not None:
        return uploaded_input, new_cache
    if _has_valid_canvas_content(canvas_input):
        return canvas_input, canvas_input
    if _has_valid_canvas_content(cached_canvas):
        return cached_canvas, cached_canvas
    raise gr.Error("Please draw a digit on the canvas or upload an image first.")


def build_app(registry: ModelRegistry | None = None) -> gr.Blocks:
    """Construct the four-tab Gradio Blocks interface."""
    reg = registry or ModelRegistry()
    temp_dir = Path(tempfile.mkdtemp(prefix="handwriting_ai_ui_"))

    def handle_recognize(
        canvas_img: Any,
        upload_img: Any,
        cached_canvas: Any,
    ) -> tuple[Image.Image, Image.Image, str, Image.Image, Any]:
        recognizer = reg.get_recognizer()
        active_input, updated_cache = _select_active_image(canvas_img, upload_img, cached_canvas)
        try:
            result = recognizer.predict(active_input)
        except ValueError as exc:
            raise gr.Error(str(exc)) from exc

        upscaled_28 = result.preprocessed_image.resize((224, 224), Image.Resampling.NEAREST)
        display_symbol = result.character or str(result.digit)
        prediction_html = (
            '<div class="prediction-card">'
            "<div>Predicted Character / Digit</div>"
            f'<div class="prediction-digit">{display_symbol}</div>'
            f'<div class="prediction-confidence">Confidence: <strong>{result.confidence * 100:.2f}%</strong> (Class {result.digit})</div>'
            "</div>"
        )
        chart_img = _render_probability_bar_chart(result.probability_distribution, result.digit)
        return result.original_image, upscaled_28, prediction_html, chart_img, updated_cache

    def handle_generate(
        digit: str | int,
        count: int,
        temperature: float,
        seed_val: float | int | None,
    ) -> tuple[list[tuple[Image.Image, str]], str, str]:
        generator = reg.get_generator()
        seed = _parse_optional_seed(seed_val)
        try:
            class_idx = char_to_index(digit, num_classes=generator.num_classes)
            char_label = index_to_char(class_idx, generator.num_classes)
            generated = generator.generate(
                digit=class_idx,
                count=int(count),
                temperature=float(temperature),
                seed=seed,
            )
        except ValueError as exc:
            raise gr.Error(str(exc)) from exc

        gallery_items: list[tuple[Image.Image, str]] = []
        indiv_dir = temp_dir / f"gen_char_{class_idx}"
        saved_files = generated.save_individual(indiv_dir, prefix=f"char_{char_label}", scale=4)

        for idx, img in enumerate(generated):
            upscaled = upscale_and_sharpen_pil(img, (112, 112))
            gallery_items.append((upscaled, f"'{char_label}' #{idx + 1}"))

        zip_path = temp_dir / f"generated_char_{char_label}_individual.zip"
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for file_path in saved_files:
                zf.write(file_path, arcname=file_path.name)

        grid_path = temp_dir / f"generated_char_{char_label}_grid.png"
        generated.save_grid(grid_path, padding=2, scale=4)

        return gallery_items, str(grid_path), str(zip_path)

    def handle_pipeline(
        canvas_img: Any,
        upload_img: Any,
        count: int,
        style_consistency: float,
        temperature: float,
        seed_val: float | int | None,
        cached_canvas: Any,
    ) -> tuple[Image.Image, str, list[tuple[Image.Image, str]], Any]:
        pipeline = reg.get_pipeline()
        active_input, updated_cache = _select_active_image(canvas_img, upload_img, cached_canvas)
        seed = _parse_optional_seed(seed_val)

        try:
            pipe_res = pipeline.run(
                image=active_input,
                count=int(count),
                temperature=float(temperature),
                seed=seed,
                style_consistency=float(style_consistency),
            )
        except ValueError as exc:
            raise gr.Error(str(exc)) from exc

        rec = pipe_res.recognition
        num_classes = pipeline.recognizer.num_classes
        rec_symbol = rec.character or index_to_char(rec.digit, num_classes)
        upscaled_28 = rec.preprocessed_image.resize((224, 224), Image.Resampling.NEAREST)
        summary_html = (
            '<div class="prediction-card">'
            "<div>Recognized Input Character / Digit</div>"
            f'<div class="prediction-digit">{rec_symbol}</div>'
            f'<div class="prediction-confidence">'
            f"Input Confidence: <strong>{rec.confidence * 100:.2f}%</strong> &nbsp;|&nbsp; "
            f"Generator Agreement: <strong>{pipe_res.agreement_rate * 100:.1f}%</strong>"
            "</div>"
            "</div>"
        )

        gallery_items: list[tuple[Image.Image, str]] = []
        for idx, ev in enumerate(pipe_res.evaluations):
            upscaled_var = upscale_and_sharpen_pil(ev.image, (112, 112))
            pred_sym = index_to_char(ev.predicted_digit, num_classes)
            caption = f"Pred: '{pred_sym}' ({ev.confidence * 100:.1f}%)"
            gallery_items.append((upscaled_var, caption))

        return upscaled_28, summary_html, gallery_items, updated_cache

    def handle_sequence(
        text: str,
        spacing: int,
        style_consistency: float,
        shared_latent: bool,
        temperature: float,
        output_height: int,
        rotation_deg: float,
        vertical_shift: int,
        scale_jitter: float,
        seed_val: float | int | None,
    ) -> tuple[Image.Image, str]:
        generator = reg.get_generator()
        seed = _parse_optional_seed(seed_val)
        out_path = temp_dir / "handwritten_sequence.png"
        effective_consistency = 1.0 if bool(shared_latent) else float(style_consistency)
        try:
            seq_img = generator.generate_sequence(
                text=text,
                spacing=int(spacing),
                temperature=float(temperature),
                seed=seed,
                shared_latent=bool(shared_latent),
                style_consistency=effective_consistency,
                output_height=int(output_height),
                max_rotation_deg=float(rotation_deg),
                max_vertical_shift=int(vertical_shift),
                scale_jitter=float(scale_jitter),
                output_path=out_path,
            )
        except ValueError as exc:
            raise gr.Error(str(exc)) from exc

        return seq_img, str(out_path)

    def handle_interpolation(
        digit: str | int,
        steps: int,
        seed_start: float | int,
        seed_end: float | int,
        temperature: float,
    ) -> tuple[Image.Image, str]:
        generator = reg.get_generator()
        s_start = _parse_optional_seed(seed_start)
        s_end = _parse_optional_seed(seed_end)
        if s_start is None or s_end is None:
            raise gr.Error("Both start and end seeds must be non-negative integers.")

        try:
            class_idx = char_to_index(digit, num_classes=generator.num_classes)
            interp = generator.interpolate(
                digit=class_idx,
                steps=int(steps),
                seed_start=s_start,
                seed_end=s_end,
                temperature=float(temperature),
            )
        except ValueError as exc:
            raise gr.Error(str(exc)) from exc

        out_path = temp_dir / f"interpolation_char_{class_idx}.png"
        strip_img = interp.to_grid(nrow=int(steps), padding=2, scale=3)
        strip_img.save(out_path, format="PNG")
        return strip_img, str(out_path)

    def handle_dimension_explorer(
        digit: str | int,
        base_seed: float | int,
        sweep_dim: int,
        z0: float,
        z1: float,
        z2: float,
        z3: float,
        z4: float,
        z5: float,
        z6: float,
        z7: float,
    ) -> tuple[Image.Image, Image.Image, str]:
        generator = reg.get_generator()
        seed = _parse_optional_seed(base_seed)
        overrides = [float(z0), float(z1), float(z2), float(z3), float(z4), float(z5), float(z6), float(z7)]

        try:
            class_idx = char_to_index(digit, num_classes=generator.num_classes)
            modified = generator.modify_latent_dimensions(
                digit=class_idx,
                dimension_overrides=overrides,
                base_seed=seed,
            )
            base_z = modified.latents[0]
            traversal = generator.traverse_dimension(
                digit=class_idx,
                dim_index=int(sweep_dim),
                min_val=-3.0,
                max_val=3.0,
                steps=9,
                base_z=base_z,
            )
        except ValueError as exc:
            raise gr.Error(str(exc)) from exc

        single_preview = upscale_and_sharpen_pil(modified[0], (168, 168))
        traversal_strip = traversal.to_grid(nrow=9, padding=2, scale=3)
        out_path = temp_dir / f"latent_dim_{sweep_dim}_traversal.png"
        traversal_strip.save(out_path, format="PNG")
        return single_preview, traversal_strip, str(out_path)

    with gr.Blocks(title="Bidirectional Handwritten Digit AI") as demo:
        gr.Markdown(
            """
            <div class="app-header">
            <h1>Bidirectional Handwritten Digit Recognition & Generation</h1>
            <p>Convolutional Neural Network (CNN) Classifier + Conditional Variational Autoencoder (CVAE) Generator</p>
            </div>
            """
        )
        status_md = gr.Markdown(reg.status_markdown())

        with gr.Tabs():
            # ==================================================================
            # TAB 1: RECOGNIZE
            # ==================================================================
            with gr.TabItem("1. Recognize"):
                rec_cache_state = gr.State(None)
                with gr.Row():
                    with gr.Column(scale=5):
                        gr.Markdown("### Draw or Upload a Handwritten Digit")
                        rec_canvas = gr.Sketchpad(
                            label="Interactive Drawing Canvas",
                            type="pil",
                            image_mode="RGBA",
                            canvas_size=(280, 280),
                            height=300,
                        )
                        rec_upload = gr.Image(
                            label="Or Upload an Image (overrides canvas when provided)",
                            type="pil",
                            height=200,
                        )
                        with gr.Row():
                            rec_clear_btn = gr.Button("Clear Inputs", variant="secondary")
                            rec_predict_btn = gr.Button("Predict Digit", variant="primary")

                    with gr.Column(scale=7):
                        gr.Markdown("### Recognition Output & Preprocessing Inspection")
                        rec_prediction_html = gr.HTML(
                            '<div class="prediction-card">Draw or upload a digit and click <strong>Predict Digit</strong>.</div>'
                        )
                        with gr.Row():
                            rec_orig_preview = gr.Image(
                                label="Original Input Preview",
                                type="pil",
                                interactive=False,
                                height=190,
                            )
                            rec_prep_preview = gr.Image(
                                label="Preprocessed 28x28 Tensor Preview",
                                type="pil",
                                interactive=False,
                                height=190,
                            )
                        rec_prob_chart = gr.Image(
                            label="Probability Distribution Across Classes (0–9)",
                            type="pil",
                            interactive=False,
                        )

                rec_clear_btn.click(
                    fn=lambda: (None, None, None, None, '<div class="prediction-card">Canvas cleared.</div>', None, None),
                    inputs=[],
                    outputs=[
                        rec_canvas,
                        rec_upload,
                        rec_orig_preview,
                        rec_prep_preview,
                        rec_prediction_html,
                        rec_prob_chart,
                        rec_cache_state,
                    ],
                )
                rec_predict_btn.click(
                    fn=handle_recognize,
                    inputs=[rec_canvas, rec_upload, rec_cache_state],
                    outputs=[
                        rec_orig_preview,
                        rec_prep_preview,
                        rec_prediction_html,
                        rec_prob_chart,
                        rec_cache_state,
                    ],
                )

            # ==================================================================
            # TAB 2: GENERATE
            # ==================================================================
            char_choices = list(EMNIST_BYCLASS_CHARS)
            with gr.TabItem("2. Generate"):
                with gr.Row():
                    with gr.Column(scale=4):
                        gr.Markdown("### Conditional CVAE Controls")
                        gen_digit = gr.Dropdown(
                            choices=char_choices,
                            value="A",
                            label="Target Character / Digit (0–9, A–Z, a–z)",
                        )
                        gen_count = gr.Slider(
                            minimum=1,
                            maximum=64,
                            value=16,
                            step=1,
                            label="Number of Variations",
                        )
                        gen_temp = gr.Slider(
                            minimum=0.1,
                            maximum=2.5,
                            value=0.45,
                            step=0.05,
                            label="Sampling Temperature (z ~ N(0, T²I))",
                        )
                        gen_seed = gr.Number(
                            value=42,
                            precision=0,
                            label="Optional Random Seed (-1 for random)",
                        )
                        gen_btn = gr.Button("Generate Handwritten Variations", variant="primary")

                        gr.Markdown("### Export Generated Digits")
                        gen_grid_download = gr.File(label="Download Complete Image Grid (PNG)")
                        gen_indiv_download = gr.File(label="Download Individual Images (ZIP of PNGs)")

                    with gr.Column(scale=8):
                        gr.Markdown("### Generated Handwritten Variations")
                        gen_gallery = gr.Gallery(
                            label="CVAE Decoder Samples",
                            columns=4,
                            height=520,
                            object_fit="contain",
                        )

                gen_btn.click(
                    fn=handle_generate,
                    inputs=[gen_digit, gen_count, gen_temp, gen_seed],
                    outputs=[gen_gallery, gen_grid_download, gen_indiv_download],
                )

            # ==================================================================
            # TAB 3: PIPELINE
            # ==================================================================
            with gr.TabItem("3. Pipeline"):
                pipe_cache_state = gr.State(None)
                with gr.Row():
                    with gr.Column(scale=4):
                        gr.Markdown("### 1. Input Handwritten Digit")
                        pipe_canvas = gr.Sketchpad(
                            label="Draw a Digit",
                            type="pil",
                            image_mode="RGBA",
                            canvas_size=(280, 280),
                            height=280,
                        )
                        pipe_upload = gr.Image(
                            label="Or Upload an Image",
                            type="pil",
                            height=180,
                        )
                        pipe_count = gr.Slider(
                            minimum=1,
                            maximum=32,
                            value=12,
                            step=1,
                            label="Variations to Generate",
                        )
                        pipe_style_consistency = gr.Slider(
                            minimum=0.0,
                            maximum=1.0,
                            value=0.75,
                            step=0.05,
                            label="Preserve Drawn Handwriting Style (0 = Random, 0.75 = Same Hand)",
                        )
                        pipe_temp = gr.Slider(
                            minimum=0.1,
                            maximum=2.0,
                            value=0.45,
                            step=0.05,
                            label="Generator Temperature",
                        )
                        pipe_seed = gr.Number(
                            value=42,
                            precision=0,
                            label="Optional Seed (-1 for random)",
                        )
                        with gr.Row():
                            pipe_clear_btn = gr.Button("Clear", variant="secondary")
                            pipe_run_btn = gr.Button("Recognize & Generate", variant="primary")

                    with gr.Column(scale=8):
                        gr.Markdown("### 2. Recognition & Re-Verified Generated Variations")
                        with gr.Row():
                            pipe_summary_html = gr.HTML(
                                '<div class="prediction-card">Draw or upload a digit to run the bidirectional pipeline.</div>'
                            )
                            pipe_prep_preview = gr.Image(
                                label="Preprocessed Input (28x28)",
                                type="pil",
                                interactive=False,
                                height=160,
                            )
                        pipe_gallery = gr.Gallery(
                            label="Generated Variations (Classified by Frozen CNN)",
                            columns=4,
                            height=440,
                            object_fit="contain",
                        )

                pipe_clear_btn.click(
                    fn=lambda: (None, None, None, '<div class="prediction-card">Cleared.</div>', None, None),
                    inputs=[],
                    outputs=[pipe_canvas, pipe_upload, pipe_prep_preview, pipe_summary_html, pipe_gallery, pipe_cache_state],
                )
                pipe_run_btn.click(
                    fn=handle_pipeline,
                    inputs=[pipe_canvas, pipe_upload, pipe_count, pipe_style_consistency, pipe_temp, pipe_seed, pipe_cache_state],
                    outputs=[pipe_prep_preview, pipe_summary_html, pipe_gallery, pipe_cache_state],
                )

            # ==================================================================
            # TAB 4: EXPLORE
            # ==================================================================
            with gr.TabItem("4. Explore"):
                gr.Markdown("### A. Handwritten Word, Sentence & Number Sequence Generation")
                with gr.Row():
                    with gr.Column(scale=5):
                        seq_text = gr.Textbox(
                            value="Hello World 2026",
                            label="Alphanumeric Text Sequence (letters A–Z, a–z, digits 0–9, and spaces)",
                            placeholder="e.g., Hello World 2026 or Bowhead AI 007",
                        )
                        with gr.Row():
                            seq_spacing = gr.Slider(
                                minimum=-6,
                                maximum=24,
                                value=4,
                                step=1,
                                label="Character Spacing (px)",
                            )
                            seq_height = gr.Slider(
                                minimum=28,
                                maximum=140,
                                value=64,
                                step=4,
                                label="Output Resolution Height (px)",
                            )
                        seq_consistency = gr.Slider(
                            minimum=0.0,
                            maximum=1.0,
                            value=0.85,
                            step=0.05,
                            label="Writer Style Consistency (0.0 = Random Writers, 0.85 = Same Hand, 1.0 = Exact Shared Latent)",
                        )
                        seq_shared = gr.Checkbox(
                            value=False,
                            label="Force 100% Identical Shared Latent Vector Across All Digits",
                        )
                        with gr.Accordion("Handwriting Variation Controls (Rotation, Alignment, Scale)", open=False):
                            seq_temp = gr.Slider(
                                minimum=0.1,
                                maximum=2.5,
                                value=0.45,
                                step=0.05,
                                label="Sampling Temperature",
                            )
                            seq_rot = gr.Slider(
                                minimum=0.0,
                                maximum=18.0,
                                value=0.0,
                                step=1.0,
                                label="Max Rotation Jitter (degrees)",
                            )
                            seq_vshift = gr.Slider(
                                minimum=0,
                                maximum=6,
                                value=0,
                                step=1,
                                label="Max Vertical Alignment Shift (px)",
                            )
                            seq_scale_jitter = gr.Slider(
                                minimum=0.0,
                                maximum=0.25,
                                value=0.0,
                                step=0.02,
                                label="Relative Scale Jitter",
                            )
                            seq_seed = gr.Number(
                                value=42,
                                precision=0,
                                label="Optional Random Seed (-1 for random)",
                            )
                        seq_btn = gr.Button("Generate Handwritten Sequence", variant="primary")

                    with gr.Column(scale=7):
                        seq_preview = gr.Image(
                            label="Generated Numerical Sequence Preview",
                            type="pil",
                            interactive=False,
                        )
                        seq_download = gr.File(label="Download Sequence PNG")

                seq_btn.click(
                    fn=handle_sequence,
                    inputs=[
                        seq_text,
                        seq_spacing,
                        seq_consistency,
                        seq_shared,
                        seq_temp,
                        seq_height,
                        seq_rot,
                        seq_vshift,
                        seq_scale_jitter,
                        seq_seed,
                    ],
                    outputs=[seq_preview, seq_download],
                )

                gr.Markdown("---")
                gr.Markdown("### B. Latent Space Linear Interpolation (`z_t = (1 - t)·z_start + t·z_end`)")
                with gr.Row():
                    with gr.Column(scale=4):
                        interp_digit = gr.Dropdown(
                            choices=char_choices,
                            value="A",
                            label="Constant Character / Digit Label",
                        )
                        interp_steps = gr.Slider(
                            minimum=3,
                            maximum=20,
                            value=10,
                            step=1,
                            label="Interpolation Steps",
                        )
                        with gr.Row():
                            interp_seed_start = gr.Number(
                                value=42,
                                precision=0,
                                label="Start Endpoint Seed",
                            )
                            interp_seed_end = gr.Number(
                                value=100,
                                precision=0,
                                label="End Endpoint Seed",
                            )
                        interp_temp = gr.Slider(
                            minimum=0.2,
                            maximum=2.0,
                            value=1.0,
                            step=0.05,
                            label="Endpoint Temperature",
                        )
                        interp_btn = gr.Button("Interpolate Latent Endpoints", variant="primary")

                    with gr.Column(scale=8):
                        interp_preview = gr.Image(
                            label="Horizontal Latent Interpolation Strip (t = 0.0 → 1.0)",
                            type="pil",
                            interactive=False,
                        )
                        interp_download = gr.File(label="Download Interpolation Strip PNG")

                interp_btn.click(
                    fn=handle_interpolation,
                    inputs=[
                        interp_digit,
                        interp_steps,
                        interp_seed_start,
                        interp_seed_end,
                        interp_temp,
                    ],
                    outputs=[interp_preview, interp_download],
                )

                gr.Markdown("---")
                gr.Markdown(
                    "### C. Individual Latent Dimension Explorer\n"
                    "Modify individual latent dimensions while keeping remaining dimensions constant to "
                    "investigate how stroke thickness, slant, curvature, and width are encoded."
                )
                with gr.Row():
                    with gr.Column(scale=5):
                        with gr.Row():
                            dim_digit = gr.Dropdown(
                                choices=char_choices,
                                value="R",
                                label="Character / Digit Label",
                            )
                            dim_base_seed = gr.Number(
                                value=42,
                                precision=0,
                                label="Baseline Latent Seed",
                            )
                            dim_sweep_idx = gr.Slider(
                                minimum=0,
                                maximum=31,
                                value=0,
                                step=1,
                                label="Dimension to Traverse (-3 → +3)",
                            )
                        with gr.Row():
                            z0_slider = gr.Slider(-3.0, 3.0, value=0.0, step=0.1, label="z[0]")
                            z1_slider = gr.Slider(-3.0, 3.0, value=0.0, step=0.1, label="z[1]")
                            z2_slider = gr.Slider(-3.0, 3.0, value=0.0, step=0.1, label="z[2]")
                            z3_slider = gr.Slider(-3.0, 3.0, value=0.0, step=0.1, label="z[3]")
                        with gr.Row():
                            z4_slider = gr.Slider(-3.0, 3.0, value=0.0, step=0.1, label="z[4]")
                            z5_slider = gr.Slider(-3.0, 3.0, value=0.0, step=0.1, label="z[5]")
                            z6_slider = gr.Slider(-3.0, 3.0, value=0.0, step=0.1, label="z[6]")
                            z7_slider = gr.Slider(-3.0, 3.0, value=0.0, step=0.1, label="z[7]")
                        dim_btn = gr.Button("Update Latent Dimension Preview", variant="primary")

                    with gr.Column(scale=7):
                        with gr.Row():
                            dim_single_preview = gr.Image(
                                label="Modified Latent Vector Output",
                                type="pil",
                                interactive=False,
                                height=190,
                            )
                            dim_traversal_preview = gr.Image(
                                label="Selected Dimension Traversal (-3.0 to +3.0)",
                                type="pil",
                                interactive=False,
                                height=190,
                            )
                        dim_download = gr.File(label="Download Dimension Traversal Strip PNG")

                dim_btn.click(
                    fn=handle_dimension_explorer,
                    inputs=[
                        dim_digit,
                        dim_base_seed,
                        dim_sweep_idx,
                        z0_slider,
                        z1_slider,
                        z2_slider,
                        z3_slider,
                        z4_slider,
                        z5_slider,
                        z6_slider,
                        z7_slider,
                    ],
                    outputs=[dim_single_preview, dim_traversal_preview, dim_download],
                )

    return demo


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for launching the Gradio server."""
    parser = argparse.ArgumentParser(
        description="Launch the Bidirectional Handwritten Digit AI Gradio application."
    )
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Server bind address")
    parser.add_argument("--port", type=int, default=7860, help="Server port")
    parser.add_argument("--share", action="store_true", help="Create a public Gradio share link")
    parser.add_argument("--device", type=str, default="auto", help="Compute device (auto/cuda/mps/cpu)")
    parser.add_argument(
        "--classifier-checkpoint",
        type=Path,
        default=ClassifierConfig().checkpoint_path,
        help="Path to the CNN classifier checkpoint",
    )
    parser.add_argument(
        "--cvae-checkpoint",
        type=Path,
        default=CVAEConfig().checkpoint_path,
        help="Path to the CVAE generator checkpoint",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for ``python app.py``."""
    args = parse_args(argv)
    PathConfig().ensure_dirs()
    registry = ModelRegistry(
        classifier_checkpoint=args.classifier_checkpoint,
        cvae_checkpoint=args.cvae_checkpoint,
        device=args.device,
    )
    demo = build_app(registry=registry)
    demo.launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        css=CUSTOM_CSS,
    )


if __name__ == "__main__":
    main()
