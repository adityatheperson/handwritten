[← Handwritten](../README.md)

# From a drawing to a page

The classifier answers “Which character is this?” The generator answers “What could this character look like?” The two models share a vocabulary and image format, so a prediction can serve as a generation request.

## Data and representation

Each image contains one character. [Preprocessing](../data/preprocessing.py) handles transparency and ink polarity, rejects blank input, crops whitespace, fits the glyph into a 20 × 20 box, and centers it by mass on a 28 × 28 canvas. EMNIST has a separate orientation correction. The [class map](../utils/charmap.py) distinguishes uppercase and lowercase letters.

| Dataset | Training | Validation | Test |
| --- | ---: | ---: | ---: |
| Synthetic font glyphs | 49,600 | 6,200 | 6,200 |
| Additional EMNIST ByClass samples for the classifier | 55,000 | 6,200 | 6,200 |
| Combined classifier data | 104,600 | 12,400 | 12,400 |

The [font corpus builder](../data/human_font_dataset.py) draws from 24 font files in the [Google Fonts repository](https://github.com/google/fonts). It augments glyphs with changes in shape and stroke. The fonts are downloaded locally. See each family’s directory in the upstream repository for its license.

The splits share font families. A test score on this corpus measures performance on held-out glyphs and cannot establish accuracy on unseen writers. When evaluating an experiment, check that the loader uses the intended dataset and split.

## Learning to read and draw

The [CNN](../models/classifier.py) maps an image to 62 logits. Training uses cross-entropy. During inference, softmax converts the logits into a distribution over characters. A high probability indicates how strongly the classifier favors a label. It says little about whether a sample looks natural.

The [CVAE](../models/cvae.py) receives both the image and its label. Its encoder predicts a mean and log variance for a 32-dimensional latent vector. During training, the model samples with the reparameterization trick.

$$
z = \mu + \exp(\tfrac{1}{2}\log\sigma^2) \odot \epsilon,
\qquad \epsilon \sim \mathcal{N}(0,I)
$$

The decoder receives the label and latent vector and reconstructs a grayscale image. The [loss](../training/losses.py) combines binary cross-entropy summed over pixels with a KL penalty summed over latent dimensions. The batch loss averages those per-image values.

$$
\mathcal{L} = \mathrm{BCE}(x, \hat{x}) + \beta D_{\mathrm{KL}}(q(z\mid x,y)\,\|\,\mathcal{N}(0,I))
$$

Training uses a default beta of 0.85. Paper Studio's temperature affects sampling after training. The two controls operate at different stages.

## How Paper Studio builds a page

1. **Choose a style.** A seed selects and blends encoded reference fonts when available. With drawings, the [matcher](../inference/anchors.py) compares each sample to the same character across the font bank and blends the closest references. It uses the supplied encodings for the characters you drew.
2. **Generate each glyph.** The decoder renders 28 × 28 pixels. Neighboring letters share subtle variations in movement, with smaller changes between individual glyphs.
3. **Trace the ink.** The [stroke renderer](../inference/ink.py) follows centerlines, bridges short gaps supported by faint ink, fits cubic splines and sizes them before applying a round nib at 4× resolution. This smoothing cannot recover detail the decoder missed.
4. **Lay out the page.** [Spacing](../inference/writing.py) depends on facing edges. The [compositor](../inference/paper_renderer.py) measures words, wraps long text, and applies ink to a fixed paper template. A small set of punctuation marks is drawn separately.

The model learns isolated glyphs. It does not observe pen trajectories, connected cursive, or verified writer identities. Check loops, dots, descenders and repeated letters when comparing outputs.
