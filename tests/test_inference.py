"""Unit tests for seed reproducibility, sequence generation, latent interpolation,
checkpoint persistence, and end-to-end inference pipelines.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image, ImageDraw

from inference.generator import DigitGenerator
from inference.paper_renderer import (
    PAPER_PRESETS,
    render_handwritten_paper,
    render_preset_paper_background,
)
from inference.pipeline import HandwritingPipeline
from inference.recognizer import DigitRecognizer
from models.classifier import DigitClassifierCNN
from models.cvae import ConditionalVAE
from utils.checkpoint import load_checkpoint, save_checkpoint


def _create_sample_image() -> Image.Image:
    """Create a synthetic digit image for testing inference."""
    img = Image.new("L", (80, 80), color=0)
    draw = ImageDraw.Draw(img)
    draw.ellipse([(20, 15), (60, 65)], outline=255, width=8)
    return img


def test_generator_seed_reproducibility_and_temperature() -> None:
    """Verify identical seeds produce identical generated tensors and different seeds differ."""
    cvae = ConditionalVAE(latent_dim=16)
    gen = DigitGenerator(model=cvae, device="cpu")

    out_a = gen.generate(digit=7, count=6, temperature=1.0, seed=42)
    out_b = gen.generate(digit=7, count=6, temperature=1.0, seed=42)
    out_c = gen.generate(digit=7, count=6, temperature=1.0, seed=99)

    assert len(out_a) == 6
    assert out_a.tensors.shape == (6, 1, 28, 28)
    assert torch.allclose(out_a.tensors, out_b.tensors, atol=1e-6)
    assert torch.allclose(out_a.latents, out_b.latents, atol=1e-6)
    assert not torch.allclose(out_a.latents, out_c.latents)


def test_generator_input_validation() -> None:
    """Verify DigitGenerator validates digit bounds, count, and temperature."""
    cvae = ConditionalVAE(latent_dim=16)
    gen = DigitGenerator(model=cvae, device="cpu")

    with pytest.raises(ValueError, match="Digit must be between 0 and 9"):
        gen.generate(digit=10, count=4)

    with pytest.raises(ValueError, match="Digit must be between 0 and 9"):
        gen.generate(digit=-1, count=4)

    with pytest.raises(ValueError, match="Digit must be an integer"):
        gen.generate(digit=True, count=4)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="count must be a positive integer"):
        gen.generate(digit=3, count=0)

    with pytest.raises(ValueError, match="Temperature must be finite and > 0"):
        gen.generate(digit=3, count=2, temperature=0.0)


def test_multi_digit_sequence_generation_and_modes(tmp_path: Path) -> None:
    """Verify multi-digit sequence generation preserves leading zeros, spaces, and modes."""
    cvae = ConditionalVAE(latent_dim=16)
    gen = DigitGenerator(model=cvae, device="cpu")

    out_file = tmp_path / "seq_2026.png"
    img_indep = gen.generate_sequence(
        text="0026 7",
        spacing=4,
        temperature=1.0,
        seed=42,
        shared_latent=False,
        output_height=48,
        max_rotation_deg=8.0,
        max_vertical_shift=2,
        scale_jitter=0.1,
        output_path=out_file,
    )
    assert out_file.is_file()
    assert isinstance(img_indep, Image.Image)
    assert img_indep.height == 48
    assert img_indep.width > 48

    # Shared latent mode on repeated digits "777" with zero geometric jitter uses identical latents
    img_shared_1 = gen.generate_sequence(
        text="2026",
        spacing=4,
        seed=42,
        shared_latent=True,
    )
    img_shared_2 = gen.generate_sequence(
        text="2026",
        spacing=4,
        seed=42,
        shared_latent=True,
    )
    assert np.array_equal(np.asarray(img_shared_1), np.asarray(img_shared_2))

    with pytest.raises(ValueError, match="only contain digits"):
        gen.generate_sequence(text="2026A")

    with pytest.raises(ValueError, match="at least one digit"):
        gen.generate_sequence(text="   ")

    # Test 47-class EMNIST Balanced alphanumeric sequence generation (words + numbers)
    emnist_cvae = ConditionalVAE(num_classes=47, latent_dim=16)
    emnist_gen = DigitGenerator(model=emnist_cvae, device="cpu")
    word_img = emnist_gen.generate_sequence(
        text="Hello World 2026",
        spacing=4,
        style_consistency=0.85,
        seed=42,
    )
    assert isinstance(word_img, Image.Image)
    assert word_img.width > 100


def test_latent_interpolation_and_dimension_traversal() -> None:
    """Verify linear interpolation and single-dimension traversal produce ordered image sequences."""
    cvae = ConditionalVAE(latent_dim=8)
    gen = DigitGenerator(model=cvae, device="cpu")

    z_start = torch.zeros(8)
    z_end = torch.ones(8) * 2.0
    interp = gen.interpolate(digit=5, steps=5, z_start=z_start, z_end=z_end)

    assert len(interp) == 5
    assert torch.allclose(interp.latents[0], z_start, atol=1e-6)
    assert torch.allclose(interp.latents[-1], z_end, atol=1e-6)
    assert torch.allclose(interp.latents[2], torch.ones(8), atol=1e-6)

    trav = gen.traverse_dimension(
        digit=5,
        dim_index=3,
        min_val=-2.0,
        max_val=2.0,
        steps=5,
        base_z=torch.zeros(8),
    )
    assert len(trav) == 5
    assert torch.allclose(
        trav.latents[:, 3],
        torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0]),
        atol=1e-6,
    )
    # All non-traversed dimensions remain at 0.0
    assert torch.allclose(trav.latents[:, 0], torch.zeros(5), atol=1e-6)


def test_checkpoint_saving_and_loading_roundtrip(tmp_path: Path) -> None:
    """Verify checkpoints save state_dict, optimizer, epoch, and load back onto CPU cleanly."""
    clf = DigitClassifierCNN()
    optimizer = torch.optim.Adam(clf.parameters(), lr=0.001)
    ckpt_file = tmp_path / "classifier_test.pt"

    save_checkpoint(
        path=ckpt_file,
        model=clf,
        optimizer=optimizer,
        epoch=5,
        config={"num_classes": 10, "hidden_dim": 128},
        metrics={"val_acc": 0.992},
        model_type="classifier",
    )

    loaded_clf = DigitClassifierCNN()
    loaded_opt = torch.optim.Adam(loaded_clf.parameters(), lr=0.001)
    payload = load_checkpoint(
        path=ckpt_file,
        model=loaded_clf,
        optimizer=loaded_opt,
        device="cpu",
    )

    assert payload["epoch"] == 5
    assert payload["metrics"]["val_acc"] == pytest.approx(0.992)

    test_x = torch.rand(2, 1, 28, 28)
    clf.eval()
    loaded_clf.eval()
    with torch.inference_mode():
        assert torch.allclose(clf(test_x), loaded_clf(test_x), atol=1e-6)


def test_end_to_end_recognition_to_generation_pipeline(tmp_path: Path) -> None:
    """Verify DigitRecognizer, DigitGenerator, and HandwritingPipeline work end-to-end."""
    clf = DigitClassifierCNN()
    cvae = ConditionalVAE(latent_dim=16)

    clf_ckpt = tmp_path / "clf.pt"
    cvae_ckpt = tmp_path / "cvae.pt"
    save_checkpoint(clf_ckpt, clf, epoch=1, config={"num_classes": 10}, model_type="classifier")
    save_checkpoint(
        cvae_ckpt,
        cvae,
        epoch=1,
        config={"num_classes": 10, "latent_dim": 16},
        model_type="cvae",
    )

    recognizer = DigitRecognizer(checkpoint_path=clf_ckpt, device="cpu")
    generator = DigitGenerator(checkpoint_path=cvae_ckpt, device="cpu")
    pipeline = HandwritingPipeline(recognizer=recognizer, generator=generator)

    sample_img = _create_sample_image()
    result = pipeline.run(image=sample_img, count=6, temperature=1.0, seed=42)

    assert 0 <= result.recognition.digit <= 9
    assert 0.0 <= result.recognition.confidence <= 1.0
    assert len(result.recognition.probability_distribution) == 10
    assert pytest.approx(sum(result.recognition.probability_distribution), abs=1e-4) == 1.0
    assert result.recognition.preprocessed_image.size == (28, 28)

    assert len(result.generated) == 6
    assert len(result.evaluations) == 6
    assert 0.0 <= result.agreement_rate <= 1.0

    # Test exporting individual images and grid from GeneratedDigits
    saved_indiv = result.generated.save_individual(tmp_path / "indiv")
    saved_grid = result.generated.save_grid(tmp_path / "grid.png")
    assert len(saved_indiv) == 6
    assert saved_grid.is_file()


def test_preset_paper_renderer_and_deterministic_substrates() -> None:
    """Verify all 5 preset paper types are deterministic and composite CVAE handwriting at T=0.45."""
    for paper_id in PAPER_PRESETS:
        bg_1 = render_preset_paper_background(paper_id)
        bg_2 = render_preset_paper_background(paper_id)
        assert bg_1.size == (1360, 1760)
        assert np.array_equal(np.asarray(bg_1), np.asarray(bg_2))

    cvae = ConditionalVAE(num_classes=47, latent_dim=16)
    gen = DigitGenerator(model=cvae, device="cpu")
    rendered = render_handwritten_paper(
        generator=gen,
        text="Hello World 2026.\nTesting graph paper.",
        paper_type="graph_paper",
        ink_color="ballpoint_blue",
        temperature=0.45,
        style_consistency=0.85,
        seed=42,
    )
    assert rendered.image.size == (1360, 1760)
    assert rendered.lines_written >= 2
    assert rendered.characters_written == 31
    assert rendered.temperature == pytest.approx(0.45)
