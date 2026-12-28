# Agent Guide

## Scope and current state

This guide applies to the entire repository. This is a local PyTorch handwriting
recognition and generation project, expanded from MNIST digits to 62 alphanumeric
classes. Do not assume older digit-only descriptions in `README.md`, `PRODUCT.md`,
or model docstrings describe the current defaults. Check implementation and
checkpoint metadata before changing behavior or reporting results.

### Applications

- `app.py`: original four-tab Gradio workbench (Recognize, Generate, Pipeline,
  Explore), normally at `http://127.0.0.1:7860`.
- `paper_app.py`: separate FastAPI stationery editor, normally at
  `http://127.0.0.1:7861`.
- Both use local checkpoints; neither should substitute fabricated predictions,
  pretrained models, or external generative AI services for actual inference.
- Do not assume servers are running or reuse historical process IDs. Inspect the
  current listener before restarting a server, and stop only the intended process.

## Local commands

Run from the repository root. Prefer the existing virtual environment:

```bash
.venv/bin/python -m pytest -q
.venv/bin/python app.py
.venv/bin/python paper_app.py
.venv/bin/python -m training.train_classifier --dataset hybrid_62 --epochs 10
.venv/bin/python -m training.train_generator --dataset human_handwriting --epochs 25 --beta 0.85
.venv/bin/python -m evaluation.evaluate_classifier
.venv/bin/python -m evaluation.evaluate_generator
.venv/bin/python -m evaluation.visualize_latent
.venv/bin/tensorboard --logdir logs
```

For a fresh environment, use Python 3.11+, create `.venv`, and install
`requirements.txt`. Device selection is CUDA, then Apple Silicon MPS, then CPU.
Use each training script's `--help` for overrides, resume paths, and `--max-batches`
smoke tests. Full training overwrites default checkpoints and output artifacts;
use separate checkpoint paths for experiments and preserve useful existing weights.

## Code map

- `config.py`: configuration dataclasses, paths, training defaults.
- `data/dataset.py`: dataset dispatch and reproducible loaders; the historical
  `load_mnist_datasets` / `get_mnist_dataloaders` names also cover other datasets.
- `data/preprocessing.py`: grayscale conversion, alpha handling, polarity
  correction, whitespace crop, aspect-preserving fit, center-of-mass placement,
  blank rejection, and EMNIST orientation correction.
- `data/human_font_dataset.py`: downloads handwriting fonts, renders and augments
  glyphs, caches the synthetic font corpus.
- `models/`: CNN classifier, CVAE encoder/decoder, explicit reparameterization.
- `training/`: separate classifier and CVAE training loops and losses.
- `inference/recognizer.py`, `generator.py`, `pipeline.py`: reusable model APIs.
- `inference/paper_renderer.py`: fixed paper templates, encoded writer-reference
  bank, seed profiles, stroke normalization, baseline layout, and ink compositing.
- `utils/charmap.py`: authoritative character/index mapping.
- `utils/visualization.py`: grids, plots, smoothing and sharpening filters.
- `tests/`: architecture, losses, preprocessing, inference, checkpoint, sequence,
  and deterministic paper coverage.

## Models and data

- Default vocabulary: `0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz`.
  Class indices are not interchangeable between 10-, 47-, and 62-class models.
  Use `utils/charmap.py`, not handwritten offsets or display labels as indices.
- Current CNN defaults: 62 classes, hidden dimension 256, batch size 128,
  learning rate 0.001, 10 epochs.
- Current CVAE defaults: 62 classes, hidden dimension 384, latent dimension 32,
  beta 0.85, batch size 128, learning rate 0.001, 25 epochs.
- Inputs and native decoder outputs are grayscale `N x 1 x 28 x 28`, in `[0, 1]`.
  CNN training returns logits; inference uses softmax.
- CVAE loss sums BCE across pixels and KL across latent dimensions, then averages
  over samples. Keep these reductions consistent when comparing experiments.
- `human_handwriting`: synthetic rasterizations of 24 curated handwriting font
  files, not 24 verified human writer identities. Default 62,000 augmented samples:
  49,600 training, 6,200 validation, 6,200 test.
- `hybrid_62`: font corpus plus sampled EMNIST ByClass data (55,000 training,
  6,200 validation, 6,200 test EMNIST samples). This is approximately balanced by
  source, not an exact 50/50 or per-class-balanced mixture.
- Font-corpus splits share source fonts; scores do not establish generalization
  to unseen writers. Glyph preprocessing normalizes to a centered bounding box;
  original font baselines and writer IDs are not retained in training samples.
- EMNIST images require the transpose implemented by `get_emnist_transform()`.
  Do not apply that transpose again to user drawings or font renders.
- Preserve font licenses and provenance when adding or redistributing assets.

## Paper Studio requirements

- Paper backgrounds must remain deterministic geometric presets, independent of
  handwriting seed: College Ruled, Quad Graph, Dot Grid, Legal Pad, Archival Blank.
- Default UI sampling temperature is **0.45**; writer consistency is **0.85**.
  Training beta and inference temperature are different controls.
- Paper export is 1360 x 1760 pixels with 16 baseline slots. Text wraps using
  measured glyph widths. Do not silently clip or misreport overflow as written.
- Preserve consistent stroke width within a document while permitting distinct
  document-level nib width, slant, proportions, size, and rhythm across seeds.
- Writer profiles currently blend per-character CVAE encodings of cached reference
  fonts and add latent perturbations. The model is not explicitly writer-conditioned;
  do not claim guaranteed style disentanglement or faithful user handwriting cloning.
- Smoothing, skeletonization, and nib dilation are postprocessing, not learned
  higher-resolution detail. Inspect loops, dots, crossbars, and descenders after edits.
- Preserve both applications; do not replace the diagnostic UI with Paper Studio.

## Known implementation caveats

- `training/train_generator.py` contains perceptual/classifier-loss support and
  a classifier-loading message, but its main training loop currently passes
  `frozen_classifier=None`. Do not report guidance as enabled based on that log.
- `render_handwritten_paper` currently accepts `recognizer` and `best_of_k` but
  the writer-profile path does not use them for candidate ranking. Do not claim
  best-of-K filtering is active without verifying the execution path.
- Checkpoint paths are reused across experiments. Read `config`, `epoch`, and
  `metrics` from the actual file; historical chat or README metrics may describe
  different datasets and objectives.
- Evaluation loaders currently derive defaults independently of checkpoint dataset
  provenance. Verify the selected dataset/split matches the checkpoint before
  treating evaluation commands as meaningful benchmarks.
- Paper Studio currently stores the last exported PNG on the shared service
  instance. Treat it as a local single-user tool, not a multi-user deployment.

## Engineering and verification

- Keep model, training, inference, rendering, and UI responsibilities separate.
  Use type annotations, descriptive errors, and configurable dimensions.
- Use `eval()` and `torch.inference_mode()` for inference; freeze evaluator weights
  without blocking gradients into generated images when implementing training losses.
- Handle opaque RGBA using RGB luminance, not the alpha channel. Keep regression
  tests for opaque/transparent inputs and genuine blank canvases.
- Validate seed reproducibility, all supported labels, checkpoint round trips, and
  compatibility across devices. Use checkpoint architecture metadata when loading.
- After renderer changes, test repeated seeds, different seeds, long words,
  explicit newlines, all paper stocks, punctuation, lowercase dots and descenders.
- Run tests and inspect actual rendered outputs; passing shape tests alone does
  not prove legibility, naturalness, or writer diversity. Report measured results
  honestly; classifier confidence is not a realism metric.
- For frontend work, follow the Impeccable skill when available. Preserve the
  user-approved cartographic control layout with white/slate/cobalt workbench
  colors. `DESIGN.md` and `.impeccable/surfaces/paper-app-py.md` record the visual
  direction; check them against current code because some model references are old.
- Keep datasets, checkpoints, generated outputs, logs, and virtual environments
  out of Git. Do not discard unrelated user changes or overwrite experimental
  artifacts without checking their purpose.
