<p align="center">
  <img src="docs/wordmark.svg" width="100%" alt="Handwritten — illustrated project wordmark">
</p>

<p align="center"><strong>Recognize a character, generate variations, or turn a passage into a handwritten page.</strong></p>
<p align="center">
  <a href="#run-locally">Run locally</a> ·
  <a href="#try-paper-studio">Try Paper Studio</a> ·
  <a href="#render-with-python">Python example</a> ·
  <a href="docs/how-it-works.md">How it works</a>
</p>

Handwritten is a local PyTorch project for **62 characters** across A–Z, a–z and 0–9. A convolutional neural network reads individual characters. A conditional variational autoencoder (CVAE) draws them. A separate renderer turns those small grayscale images into smooth ink on paper.

| App | What you can do | Local address |
| --- | --- | --- |
| **[Paper Studio](paper_app.py)** · FastAPI | Compose a page, guide the style with up to three drawings, and export a 1360 × 1760 PNG. | [Port 7861](http://127.0.0.1:7861) |
| **[Model workbench](app.py)** · Gradio | Draw or upload one character, inspect predictions, generate variations, and explore the latent space. | [Port 7860](http://127.0.0.1:7860) |

## Run locally

Use Python 3.11 or newer. PyTorch selects CUDA, Apple Silicon MPS, or CPU in that order.

```bash
git clone https://github.com/adityatheperson/handwritten.git
cd handwritten
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`.

> [!IMPORTANT]
> **Model weights and datasets are separate from the source code.** A fresh clone can run the tests. To generate handwriting, train the CVAE or supply a compatible local checkpoint. Recognition and automatic sample labeling also need the classifier.

### Train the models

The first run downloads the training data. Train just the generator for Paper Studio with a numeric seed or manually labeled samples. Train both models for all features.

```bash
python -m training.train_generator --dataset human_handwriting --epochs 25 --beta 0.85
python -m training.train_classifier --dataset hybrid_62 --epochs 10
```

The default paths are `checkpoints/cvae_best.pt` and `checkpoints/classifier_best.pt`. Training can replace existing files. Use `--checkpoint-path` for separate experiments. Both training commands support `--help`.

### Start an app

```bash
python paper_app.py
```

Open [Paper Studio](http://127.0.0.1:7861). For the [model workbench](http://127.0.0.1:7860), run `python app.py` in another activated terminal. Both apps are intended for local, single-user use.

## Try Paper Studio

1. **Start with a short passage.** Try “Coffee on a cool morning.” The repeated letters make changes in spacing and shape easy to see.
2. **Compare hands.** Keep temperature at `0.45` and consistency at `0.85`. Change the seed and watch the slant, proportions and pen width change while the page stays fixed.
3. **Guide the style.** Open **Handwriting samples** and draw `a`, `d` and `m`, one per box. Correct the labels beneath the drawings if needed. The samples guide the rest of the alphabet, but a few letters cannot reliably reproduce a person's handwriting.
4. **Choose the finish.** Try blue ballpoint on college ruled paper or graphite on a dot grid. The page fits 16 lines. If the overflow warning appears, shorten the passage or reduce spacing before exporting.

## Render with Python

With the generator checkpoint available, you can render a page without running either server.

```python
from inference.generator import DigitGenerator
from inference.paper_renderer import render_handwritten_paper

generator = DigitGenerator(checkpoint_path="checkpoints/cvae_best.pt")
page = render_handwritten_paper(
    generator=generator,
    text="Field notes\nCoffee on a cool morning.",
    paper_type="dot_grid",
    ink_color="ballpoint_blue",
    seed=42,
)
if page.overflow:
    raise ValueError("The passage needs more than one page.")
page.image.save("field-notes.png")
```

## Inside the project

| Area | Start here |
| --- | --- |
| Character labels and input normalization | [Vocabulary](utils/charmap.py) · [Preprocessing](data/preprocessing.py) |
| Training data | [Dataset loaders](data/dataset.py) · [Font sources and augmentation](data/human_font_dataset.py) |
| Models and objectives | [Classifier](models/classifier.py) · [CVAE](models/cvae.py) · [Losses](training/losses.py) |
| From drawings to paper | [Sample matching](inference/anchors.py) · [Stroke tracing](inference/ink.py) · [Spacing and ink](inference/writing.py) · [Page layout](inference/paper_renderer.py) |

See [How it works](docs/how-it-works.md) for the training data, model objectives, and limits of the renderer.
