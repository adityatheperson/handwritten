"""Local anchor matching and Paper Studio request handling."""

import base64
import io

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from inference.anchors import Anchor, match_anchors
from inference.generator import DigitGenerator
from models.cvae import ConditionalVAE
from paper_app import PaperStudioService, create_paper_studio_app


def test_anchor_codes_match_each_character_and_average_repeats() -> None:
    gen = DigitGenerator(model=ConditionalVAE(num_classes=10, latent_dim=16), device="cpu")
    samples = [Anchor(i, torch.rand(1, 1, 28, 28)) for i in [1, 1, 3]]
    codes = [gen.encode_style(a.image, a.label) for a in samples]
    bank = torch.zeros(2, 10, 16)
    bank[1] = 10
    original = bank.clone()
    for reference in [None, bank]:
        table, lean, width = match_anchors(gen, samples, reference)
        torch.testing.assert_close(table[1], (codes[0] + codes[1]) / 2)
        torch.testing.assert_close(table[3], codes[2])
        assert np.isfinite([lean, width]).all()
        if reference is not None:
            assert table[5].abs().max() < 0.01
    torch.testing.assert_close(bank, original)


@pytest.fixture
def client(tmp_path) -> TestClient:
    service = PaperStudioService(classifier_checkpoint=tmp_path / "absent.pt")
    gen = DigitGenerator(model=ConditionalVAE(num_classes=10, latent_dim=16), device="cpu")
    service.get_generator = lambda: gen
    return TestClient(create_paper_studio_app(service))


def _drawing(blank: bool = False) -> dict[str, str]:
    image = Image.new("RGBA", (140, 140), "white")
    if not blank:
        ImageDraw.Draw(image).line((83, 18, 68, 115), fill="black", width=9)
    buf = io.BytesIO()
    image.save(buf, "PNG")
    return {"character": "1", "image": base64.b64encode(buf.getvalue()).decode()}


def test_manual_label_bypasses_recognition_and_repeats(client) -> None:
    body = {"text": "123", "drawings": [_drawing()]}
    first = client.post("/api/render-paper", json=body).json()
    assert first["anchored_characters"] == ["1"]
    assert first["anchored_character"] == "1"
    assert first == client.post("/api/render-paper", json=body).json()
    assert client.post("/api/render-paper", json={"text": "123"}).json()["anchored_characters"] == []


def test_blank_and_excess_samples_are_rejected(client) -> None:
    blank = client.post("/api/render-paper", json={"drawings": [_drawing(blank=True)]})
    assert blank.status_code == 400
    assert "sample 1" in blank.json()["detail"]
    assert client.post("/api/render-paper", json={"drawings": [_drawing()] * 4}).status_code == 422
