"""Unit tests for the CNN digit classification model (DigitClassifierCNN)."""

from __future__ import annotations

import pytest
import torch

from config import ClassifierConfig
from models.classifier import DigitClassifierCNN


def test_classifier_input_output_dimensions() -> None:
    """Verify CNN forward pass maps (B, 1, 28, 28) inputs to (B, 10) raw logits."""
    model = DigitClassifierCNN()
    batch_size = 8
    dummy_input = torch.rand(batch_size, 1, 28, 28)

    logits = model(dummy_input)
    assert logits.shape == (batch_size, 10)
    assert logits.dtype == torch.float32


def test_classifier_predict_proba_distribution() -> None:
    """Verify predict_proba applies softmax so class probabilities sum to 1.0."""
    model = DigitClassifierCNN()
    model.eval()
    x = torch.rand(4, 1, 28, 28)

    with torch.inference_mode():
        probs = model.predict_proba(x)

    assert probs.shape == (4, 10)
    assert torch.all(probs >= 0.0)
    assert torch.all(probs <= 1.0)
    row_sums = probs.sum(dim=-1)
    assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-5)


def test_classifier_custom_class_count_extensibility() -> None:
    """Verify architecture generalizes to larger character sets (e.g., 62 EMNIST classes)."""
    cfg = ClassifierConfig(num_classes=62, hidden_dim=256)
    model = DigitClassifierCNN.from_config(cfg)
    x = torch.rand(3, 1, 28, 28)

    logits = model(x)
    assert logits.shape == (3, 62)


def test_classifier_gradient_flow() -> None:
    """Verify gradients propagate through all convolutional and linear parameters."""
    model = DigitClassifierCNN()
    model.train()
    x = torch.rand(4, 1, 28, 28)
    targets = torch.tensor([0, 3, 7, 9], dtype=torch.long)

    logits = model(x)
    loss = torch.nn.functional.cross_entropy(logits, targets)
    loss.backward()

    for name, param in model.named_parameters():
        assert param.grad is not None, f"Missing gradient for parameter {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient in {name}"


def test_classifier_rejects_invalid_input_rank() -> None:
    """Verify 3D tensors without a batch dimension raise a clear ValueError."""
    model = DigitClassifierCNN()
    with pytest.raises(ValueError, match="Expected 4D input tensor"):
        model(torch.rand(1, 28, 28))
