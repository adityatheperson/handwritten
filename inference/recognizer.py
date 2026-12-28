"""Reusable inference interface for the CNN handwritten digit classifier.

Example API:
    recognizer = DigitRecognizer(checkpoint_path)
    result = recognizer.predict(image)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from config import ClassifierConfig
from data.preprocessing import preprocess_digit_image
from models.classifier import DigitClassifierCNN
from utils.charmap import index_to_char
from utils.checkpoint import load_checkpoint
from utils.device import get_device


@dataclass
class RecognitionResult:
    """Structured prediction output from ``DigitRecognizer.predict()``."""

    digit: int
    confidence: float
    probabilities: dict[int, float]
    probability_distribution: list[float]
    preprocessed_image: Image.Image
    preprocessed_tensor: torch.Tensor
    original_image: Image.Image
    character: str = ""

    @property
    def predicted_digit(self) -> int:
        """Alias for ``digit``."""
        return self.digit


@dataclass
class BatchRecognitionResult:
    """Structured prediction output for a batch of already-normalized 28x28 tensors."""

    digits: list[int]
    confidences: list[float]
    probabilities: list[list[float]]
    characters: list[str] | None = None


class DigitRecognizer:
    """High-level handwritten digit recognition interface backed by ``DigitClassifierCNN``."""

    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        model: DigitClassifierCNN | None = None,
        device: str | torch.device = "auto",
    ) -> None:
        self.device = get_device(device)
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path is not None else None

        if model is not None:
            self.model = model.to(self.device)
        elif self.checkpoint_path is not None:
            ckpt = load_checkpoint(self.checkpoint_path, device=self.device)
            cfg_dict = ckpt.get("config", {})
            self.model = DigitClassifierCNN(
                in_channels=int(cfg_dict.get("in_channels", 1)),
                num_classes=int(cfg_dict.get("num_classes", 10)),
                image_size=int(cfg_dict.get("image_size", 28)),
                conv1_channels=int(cfg_dict.get("conv1_channels", 32)),
                conv2_channels=int(cfg_dict.get("conv2_channels", 64)),
                hidden_dim=int(cfg_dict.get("hidden_dim", 128)),
                dropout=float(cfg_dict.get("dropout", 0.3)),
            ).to(self.device)
            self.model.load_state_dict(ckpt["model_state_dict"])
        else:
            default_path = ClassifierConfig().checkpoint_path
            self.checkpoint_path = default_path
            ckpt = load_checkpoint(default_path, device=self.device)
            cfg_dict = ckpt.get("config", {})
            self.model = DigitClassifierCNN(
                in_channels=int(cfg_dict.get("in_channels", 1)),
                num_classes=int(cfg_dict.get("num_classes", 10)),
                image_size=int(cfg_dict.get("image_size", 28)),
                conv1_channels=int(cfg_dict.get("conv1_channels", 32)),
                conv2_channels=int(cfg_dict.get("conv2_channels", 64)),
                hidden_dim=int(cfg_dict.get("hidden_dim", 128)),
                dropout=float(cfg_dict.get("dropout", 0.3)),
            ).to(self.device)
            self.model.load_state_dict(ckpt["model_state_dict"])

        self.model.eval()
        self.num_classes = self.model.num_classes

    def predict(
        self,
        image: Any,
        already_preprocessed: bool = False,
    ) -> RecognitionResult:
        """Preprocess an input image and classify its handwritten digit (0–9).

        Args:
            image: PIL Image, NumPy array, PyTorch Tensor, file path, or Gradio sketchpad dict.
            already_preprocessed: Set True only if ``image`` is already a normalized 28x28 MNIST tensor.

        Returns:
            ``RecognitionResult`` containing the predicted digit, confidence score,
            full 10-class probability distribution, and preprocessed 28x28 image.
        """
        if already_preprocessed and isinstance(image, torch.Tensor):
            tensor = image.detach().float()
            if tensor.ndim == 2:
                tensor = tensor.unsqueeze(0).unsqueeze(0)
            elif tensor.ndim == 3:
                tensor = tensor.unsqueeze(0)
            if tensor.shape[-2:] != (self.model.image_size, self.model.image_size):
                raise ValueError(
                    f"Expected 28x28 preprocessed tensor, got shape {tuple(tensor.shape)}."
                )
            arr_uint8 = (tensor.squeeze().cpu().clamp(0.0, 1.0).numpy() * 255.0).round().astype("uint8")
            pil_img = Image.fromarray(arr_uint8, mode="L")
            orig_pil = pil_img.convert("RGB")
        else:
            prep = preprocess_digit_image(
                image_input=image,
                canvas_size=self.model.image_size,
            )
            tensor = prep.tensor
            pil_img = prep.pil_image
            orig_pil = prep.original_pil

        self.model.eval()
        with torch.inference_mode():
            probs_tensor = self.model.predict_proba(tensor.to(self.device))[0].detach().cpu()

        prob_list = [float(p) for p in probs_tensor.tolist()]
        predicted_digit = int(probs_tensor.argmax().item())
        confidence = float(probs_tensor[predicted_digit].item())
        prob_dict = {idx: prob_list[idx] for idx in range(len(prob_list))}
        pred_char = index_to_char(predicted_digit, self.num_classes)

        return RecognitionResult(
            digit=predicted_digit,
            character=pred_char,
            confidence=confidence,
            probabilities=prob_dict,
            probability_distribution=prob_list,
            preprocessed_image=pil_img,
            preprocessed_tensor=tensor.detach().cpu(),
            original_image=orig_pil,
        )

    def predict_batch(self, images_tensor: torch.Tensor) -> BatchRecognitionResult:
        """Classify a batch of already-normalized ``(B, 1, 28, 28)`` tensors in ``[0, 1]``."""
        if images_tensor.ndim == 3:
            images_tensor = images_tensor.unsqueeze(1)
        if images_tensor.ndim != 4:
            raise ValueError(
                f"Expected 4D tensor (B, 1, H, W), got shape {tuple(images_tensor.shape)}."
            )

        self.model.eval()
        with torch.inference_mode():
            probs = self.model.predict_proba(images_tensor.to(self.device)).detach().cpu()
            confidences, predicted = probs.max(dim=1)

        pred_indices = [int(d) for d in predicted.tolist()]
        return BatchRecognitionResult(
            digits=pred_indices,
            characters=[index_to_char(d, self.num_classes) for d in pred_indices],
            confidences=[float(c) for c in confidences.tolist()],
            probabilities=[[float(p) for p in row] for row in probs.tolist()],
        )
