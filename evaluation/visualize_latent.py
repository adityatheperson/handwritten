"""Latent space visualization CLI utility for exploring CVAE interpolations,
single-dimension traversals, and multi-digit sequences.

Usage:
    python -m evaluation.visualize_latent
    python -m evaluation.visualize_latent --digit 5 --steps 10 --seed-start 42 --seed-end 100
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch

from config import CVAEConfig, PathConfig
from inference.generator import DigitGenerator
from utils.seed import set_seed
from utils.visualization import save_image_grid


def visualize_latent_space(
    checkpoint_path: str | Path | None = None,
    digit: int = 5,
    steps: int = 10,
    seed_start: int = 42,
    seed_end: int = 100,
    num_traversed_dims: int = 8,
    device_name: str = "auto",
    output_dir: str | Path | None = None,
) -> dict[str, Path]:
    """Generate and save latent interpolation strips, dimension traversal grids, and sequence comparisons."""
    set_seed(seed_start)
    ckpt = Path(checkpoint_path) if checkpoint_path is not None else CVAEConfig().checkpoint_path
    generator = DigitGenerator(checkpoint_path=ckpt, device=device_name)

    target_dir = (
        Path(output_dir)
        if output_dir is not None
        else PathConfig().outputs_dir / "latent"
    )
    target_dir.mkdir(parents=True, exist_ok=True)

    # 1. Single-digit linear interpolation between seed_start and seed_end
    single_interp = generator.interpolate(
        digit=digit,
        steps=steps,
        seed_start=seed_start,
        seed_end=seed_end,
    )
    single_interp_path = single_interp.save_grid(
        target_dir / f"interpolation_digit_{digit}.png",
        nrow=steps,
        padding=2,
        scale=3,
    )

    # 2. All-digits (0..9) interpolation grid between identical latent endpoints
    all_interp_tensors: list[torch.Tensor] = []
    for d in range(generator.num_classes):
        d_interp = generator.interpolate(
            digit=d,
            steps=steps,
            seed_start=seed_start,
            seed_end=seed_end,
        )
        all_interp_tensors.append(d_interp.tensors)

    all_interp_batch = torch.cat(all_interp_tensors, dim=0)
    all_interp_path = save_image_grid(
        all_interp_batch,
        output_path=target_dir / "interpolation_all_digits.png",
        nrow=steps,
        padding=2,
        scale=2,
    )

    # 3. Latent dimension traversal grid (sweeping individual dimensions from -3 to +3)
    dims_to_traverse = min(num_traversed_dims, generator.latent_dim)
    traversal_tensors: list[torch.Tensor] = []
    for dim_idx in range(dims_to_traverse):
        trav = generator.traverse_dimension(
            digit=digit,
            dim_index=dim_idx,
            min_val=-3.0,
            max_val=3.0,
            steps=steps,
            base_seed=seed_start,
        )
        traversal_tensors.append(trav.tensors)

    traversal_batch = torch.cat(traversal_tensors, dim=0)
    traversal_path = save_image_grid(
        traversal_batch,
        output_path=target_dir / f"dimension_traversals_digit_{digit}.png",
        nrow=steps,
        padding=2,
        scale=2,
    )

    # 4. Multi-digit sequence generation (Independent vs. Shared latent vector)
    seq_independent_path = target_dir / "sequence_2026_independent.png"
    generator.generate_sequence(
        text="2026",
        spacing=4,
        temperature=1.0,
        seed=seed_start,
        shared_latent=False,
        output_height=56,
        output_path=seq_independent_path,
    )

    seq_shared_path = target_dir / "sequence_2026_shared.png"
    generator.generate_sequence(
        text="2026",
        spacing=4,
        temperature=1.0,
        seed=seed_start,
        shared_latent=True,
        output_height=56,
        output_path=seq_shared_path,
    )

    print(f"[Latent Viz] Saved digit {digit} interpolation to:   {single_interp_path}")
    print(f"[Latent Viz] Saved all-digit interpolations to:     {all_interp_path}")
    print(f"[Latent Viz] Saved dimension traversal grid to:     {traversal_path}")
    print(f"[Latent Viz] Saved independent sequence ('2026') to: {seq_independent_path}")
    print(f"[Latent Viz] Saved shared-latent sequence ('2026'): {seq_shared_path}")

    return {
        "single_interpolation": single_interp_path,
        "all_digits_interpolation": all_interp_path,
        "dimension_traversals": traversal_path,
        "sequence_independent": seq_independent_path,
        "sequence_shared": seq_shared_path,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for ``python -m evaluation.visualize_latent``."""
    parser = argparse.ArgumentParser(
        description="Visualize CVAE latent space interpolations and dimension traversals."
    )
    parser.add_argument(
        "--checkpoint-path",
        type=Path,
        default=CVAEConfig().checkpoint_path,
        help="Path to the trained CVAE checkpoint",
    )
    parser.add_argument("--digit", type=int, default=5, help="Target digit (0–9) for single interpolation and traversal")
    parser.add_argument("--steps", type=int, default=10, help="Number of interpolation/traversal steps")
    parser.add_argument("--seed-start", type=int, default=42, help="Starting random seed")
    parser.add_argument("--seed-end", type=int, default=100, help="Ending random seed")
    parser.add_argument(
        "--num-dims",
        type=int,
        default=8,
        help="Number of individual latent dimensions to sweep in the traversal grid",
    )
    parser.add_argument("--device", type=str, default="auto", help="Compute device (auto/cuda/mps/cpu)")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory to save generated latent space visualizations",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for ``python -m evaluation.visualize_latent``."""
    args = parse_args(argv)
    visualize_latent_space(
        checkpoint_path=args.checkpoint_path,
        digit=args.digit,
        steps=args.steps,
        seed_start=args.seed_start,
        seed_end=args.seed_end,
        num_traversed_dims=args.num_dims,
        device_name=args.device,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
