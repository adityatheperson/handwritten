"""Transfer character-specific reference drawings to a page of CVAE glyphs."""

from dataclasses import dataclass

import numpy as np
import torch

from inference.generator import DigitGenerator


@dataclass(frozen=True)
class Anchor:
    label: int
    image: torch.Tensor  # preprocessed foreground, 28 x 28


def _geometry(image: torch.Tensor) -> tuple[float, float]:
    """Rightward lean and log aspect ratio, measured on the foreground."""
    y, x = np.nonzero(image.detach().cpu().squeeze().numpy() > 0.3)
    if not len(y):
        return 0.0, 0.0
    lean = -np.mean((x - x.mean()) * (y - y.mean())) / max(1, y.var())
    return float(lean), float(np.log((np.ptp(x) + 1) / (np.ptp(y) + 1)))


def match_anchors(
    generator: DigitGenerator, samples: list[Anchor], bank: torch.Tensor | None
) -> tuple[torch.Tensor, float, float]:
    """Return one latent per class and residual lean and width corrections."""
    labels = torch.tensor([a.label for a in samples], dtype=torch.long)
    codes = torch.stack([generator.encode_style(a.image, a.label) for a in samples])
    if bank is None:
        table = codes.mean(0).repeat(generator.num_classes, 1)
    else:
        # Compare like with like. Normalize distances per character so an
        # unusual drawing cannot outweigh the other samples by its magnitude.
        distance = (bank[:, labels] - codes).square().mean(-1)
        scores = (distance / distance.mean(0).clamp_min(1e-6)).mean(1)
        best, indices = scores.topk(min(3, len(bank)), largest=False)
        weights = torch.softmax(-best / 0.12, dim=0)
        table = (bank[indices] * weights[:, None, None]).sum(0)

    # Favor actual drawings where available, including repeated examples.
    for label in labels.unique():
        table[label] = codes[labels == label].mean(0)
    # Compensate only for proportions lost in reconstruction. Avoid adding
    # the natural lean of asymmetric letters to every other character.
    decoded = generator.decode_latents(z=table[labels], labels=labels, sharpen_strength=0.0)
    source = np.array([_geometry(a.image) for a in samples])
    reconstructed = np.array([_geometry(t) for t in decoded.tensors])
    lean, width = np.median(source - reconstructed, axis=0)
    return table, float(np.clip(lean, -0.26, 0.26)), float(np.clip(width, -0.22, 0.22))
