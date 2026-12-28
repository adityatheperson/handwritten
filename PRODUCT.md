# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users

Students, researchers, and machine learning practitioners exploring generative handwriting synthesis and composing multi-line handwritten notes on physical-style stationery sheets locally in the browser.

## Product Purpose

A local, bidirectional handwritten character recognition and generation system with a dedicated Paper Studio interface. Users select a deterministic preset paper stock (College Ruled, Graph Paper, Dot Grid, Legal Pad, or Blank Archival Sheet), type multi-line alphanumeric text, optionally anchor the writer style from a seed or a drawn reference glyph, and render coherent handwritten ink directly aligned to the paper's ruled baselines for export as a high-resolution PNG.

## Positioning

Unlike generic font renderers that stamp identical vector glyphs, or cloud generative image models that hallucinate illegible text and invent inconsistent paper backgrounds, Bowhead synthesizes every character locally through a trained 47-class EMNIST Conditional Variational Autoencoder (CVAE) with variance-preserving writer style consistency (`style_consistency = 0.85`, default `temperature = 0.45`) and composites the transparency-mapped ink onto exact, deterministic geometric paper templates.

## Operating Context

Runs locally on macOS (Apple Silicon MPS), Linux (CUDA), or CPU without external AI APIs. Consists of the four-tab ML diagnostic workbench (`app.py`) and the dedicated Paper Studio web application (`paper_app.py`).

## Capabilities and Constraints

- 47-class EMNIST Balanced CVAE generator (`checkpoints/cvae_best.pt`) and CNN recognizer (`checkpoints/classifier_best.pt`) covering digits `0–9`, uppercase `A–Z`, and distinct lowercase letters (`a, b, d, e, f, g, h, n, q, r, t`), with automatic lowercase x-height scaling for merged lowercase characters.
- Preset, deterministic paper stationery templates (never randomly generated): College Ruled, 5mm Engineering Graph Paper, Dot Grid, Yellow Legal Pad, and Blank Archival Sheet.
- Default sampling temperature fixed at `0.45` for crisp, legible letterforms, with adjustable writer consistency, character spacing, ink color (Fountain Black, Ballpoint Blue, Graphite Pencil, Archival Crimson), and optional drawn-glyph style anchoring.
- Multi-line text input with automatic word wrapping and baseline alignment to each paper template's exact line pitch.

## Evidence on Hand

- Trained EMNIST Balanced CNN classifier (`checkpoints/classifier_best.pt`, 88.63% validation accuracy across 47 classes) and MNIST CNN classifier (99.11% test accuracy).
- Trained EMNIST Balanced CVAE generator (`checkpoints/cvae_best.pt`, validation ELBO 139.75) and MNIST CVAE generator (97.80% frozen-classifier agreement).
- Supersampled Gaussian level-set stroke smoothing and sharpening pipeline (`utils/visualization.py`).

## Product Principles

1. **Deterministic Paper, Generative Ink:** Paper rulings, margins, and grids are exact geometric presets; only the handwritten character strokes vary organically through the CVAE latent space.
2. **Coherent Single-Writer Hand:** Characters across a page share a variance-preserving writer latent vector (`z_i = alpha * z_writer + sqrt(1 - alpha^2) * eps_i`) so repeated letters look written by the same person rather than stamped or disjointed.
3. **Physical Stationery Honesty:** Line heights, margin rules, and baseline offsets respect the geometry of real stationery so handwritten words sit naturally on the rules.
