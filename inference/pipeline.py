"""Unified Recognition-to-Generation Pipeline connecting the CNN classifier
and the CVAE generator.

Pipeline flow:
1. Accept a user-drawn or uploaded handwritten digit.
2. Preprocess the image into a 28x28 center-of-mass-aligned tensor.
3. Classify the digit using the frozen CNN classifier.
4. Extract the predicted digit and confidence score.
5. Pass the predicted digit into the CVAE decoder.
6. Generate multiple unique handwritten variations.
7. Run the generated images back through the CNN classifier for verification.
8. Package the input prediction, generated variations, and per-sample classifications.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from inference.generator import DigitGenerator, GeneratedDigits
from inference.recognizer import DigitRecognizer, RecognitionResult


@dataclass
class GeneratedVariationEvaluation:
    """A single generated digit variation together with its CNN verification result."""

    image: Image.Image
    target_digit: int
    predicted_digit: int
    confidence: float
    agrees_with_target: bool


@dataclass
class PipelineResult:
    """Complete output of the recognition-to-generation pipeline."""

    recognition: RecognitionResult
    generated: GeneratedDigits
    evaluations: list[GeneratedVariationEvaluation]
    agreement_rate: float


class HandwritingPipeline:
    """Bidirectional inference pipeline coupling ``DigitRecognizer`` and ``DigitGenerator``."""

    def __init__(
        self,
        recognizer: DigitRecognizer | None = None,
        generator: DigitGenerator | None = None,
        classifier_checkpoint: str | Path | None = None,
        cvae_checkpoint: str | Path | None = None,
        device: str = "auto",
    ) -> None:
        self.recognizer = recognizer or DigitRecognizer(
            checkpoint_path=classifier_checkpoint,
            device=device,
        )
        self.generator = generator or DigitGenerator(
            checkpoint_path=cvae_checkpoint,
            device=device,
        )

    def run(
        self,
        image: Any,
        count: int = 10,
        temperature: float = 1.0,
        seed: int | None = None,
        style_consistency: float = 0.7,
    ) -> PipelineResult:
        """Recognize an input digit image, generate new variations, and re-classify each variation.

        When the generator has an encoder available and ``style_consistency > 0``, the user's
        drawn image is encoded into its latent style vector ``mu_user`` and generated
        variations stay anchored to the user's handwriting style:
            z_i = alpha * mu_user + sqrt(1 - alpha^2) * eps_i

        Args:
            image: User-drawn or uploaded handwritten digit image.
            count: Number of new handwritten variations to generate.
            temperature: Latent space sampling temperature.
            seed: Optional random seed for reproducible generation.
            style_consistency: Style anchoring factor in ``[0.0, 1.0]`` (0.0 = random styles,
                1.0 = exact reconstruction of the user's drawn latent style).

        Returns:
            ``PipelineResult`` containing the input recognition result, generated images,
            per-variation CNN predictions, and overall classifier agreement rate.
        """
        prediction = self.recognizer.predict(image)

        base_z = None
        if style_consistency > 0.0 and self.generator.model is not None:
            base_z = self.generator.encode_style(
                image_tensor=prediction.preprocessed_tensor,
                digit=prediction.digit,
            )

        variations = self.generator.generate(
            digit=prediction.digit,
            count=count,
            temperature=temperature,
            seed=seed,
            style_consistency=style_consistency,
            base_z=base_z,
        )

        batch_eval = self.recognizer.predict_batch(variations.tensors)

        evaluations: list[GeneratedVariationEvaluation] = []
        matches = 0
        for idx, pil_img in enumerate(variations):
            pred_cls = batch_eval.digits[idx]
            conf = batch_eval.confidences[idx]
            agrees = pred_cls == prediction.digit
            if agrees:
                matches += 1
            evaluations.append(
                GeneratedVariationEvaluation(
                    image=pil_img,
                    target_digit=prediction.digit,
                    predicted_digit=pred_cls,
                    confidence=conf,
                    agrees_with_target=agrees,
                )
            )

        agreement_rate = matches / max(1, len(evaluations))
        return PipelineResult(
            recognition=prediction,
            generated=variations,
            evaluations=evaluations,
            agreement_rate=agreement_rate,
        )
