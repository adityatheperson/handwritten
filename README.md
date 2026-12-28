# Bidirectional Handwritten Digit Recognition & Generation System

A modular, locally runnable machine learning system built from fundamental PyTorch layers that performs **bidirectional handwritten digit intelligence**:

1. **Handwritten Digit Recognition (Image $\rightarrow$ Symbolic Digit):** Classifies $28 \times 28$ grayscale handwritten digit images ($0\text{--}9$) using a custom Convolutional Neural Network (**CNN**).
2. **Conditional Handwritten Digit Generation (Symbolic Digit $\rightarrow$ Image):** Synthesizes diverse, realistic handwritten representations of any requested digit ($0\text{--}9$) using a Convolutional Conditional Variational Autoencoder (**CVAE**).
3. **Recognition-to-Generation Pipeline:** Connects the CNN recognizer and CVAE decoder so a user can draw or upload a digit, classify it, generate new handwritten variations of that digit, and verify every generated sample with the frozen CNN classifier.
4. **Multi-Digit Sequence Synthesis:** Generates arbitrary numerical strings (e.g., `"2026"`, `"007"`, `"12 34"`) with configurable spacing, resolution, subtle geometric perturbations, and experimental independent vs. shared latent vector modes.
5. **Latent Space Exploration:** Supports linear latent interpolation ($\mathbf{z}_t = (1-t)\mathbf{z}_{\text{start}} + t\mathbf{z}_{\text{end}}$) and single-dimension latent traversals to study how stroke thickness, slant, and curvature are encoded.

---

## Table of Contents

1. [Project Directory Structure](#1-project-directory-structure)
2. [Installation & Virtual Environment Setup](#2-installation--virtual-environment-setup)
3. [Dataset & Preprocessing Pipeline](#3-dataset--preprocessing-pipeline)
4. [Why a Classification CNN Cannot Simply Be Reversed](#4-why-a-classification-cnn-cannot-simply-be-reversed)
5. [Mathematical & Architectural Foundations](#5-mathematical--architectural-foundations)
   - [5.1 Convolutional & Transposed Convolutional Layers](#51-convolutional--transposed-convolutional-layers)
   - [5.2 CNN Classifier Architecture & Tensor Shapes](#52-cnn-classifier-architecture--tensor-shapes)
   - [5.3 CVAE Architecture & Tensor Shapes](#53-cvae-architecture--tensor-shapes)
   - [5.4 Conditional Generation](#54-conditional-generation)
   - [5.5 The Reparameterization Trick](#55-the-reparameterization-trick)
   - [5.6 Latent Space Geometry](#56-latent-space-geometry)
   - [5.7 Mathematical Breakdown of Loss Functions](#57-mathematical-breakdown-of-loss-functions)
6. [Command-Line Interface & Training Instructions](#6-command-line-interface--training-instructions)
7. [Python Inference API Examples](#7-python-inference-api-examples)
8. [Evaluation Methodology & Measured Performance](#8-evaluation-methodology--measured-performance)
9. [Interactive Gradio Application](#9-interactive-gradio-application)
10. [Troubleshooting](#10-troubleshooting)
11. [Current Limitations](#11-current-limitations)
12. [Future Development Roadmap](#12-future-development-roadmap)

---

## 1. Project Directory Structure

```text
handwriting-ai/
├── README.md
├── requirements.txt
├── .gitignore
├── config.py                     # Centralized dataclasses for paths, data, CNN, and CVAE
├── app.py                        # Four-tab interactive Gradio Blocks application
├── data/
│   ├── __init__.py
│   ├── dataset.py                # MNIST downloading, 55k/5k/10k splitting, DataLoaders
│   └── preprocessing.py          # Polarity detection, 20x20 bounding box, center-of-mass alignment
├── models/
│   ├── __init__.py
│   ├── classifier.py             # DigitClassifierCNN
│   ├── encoder.py                # CVAEEncoder & one-hot label validation
│   ├── decoder.py                # CVAEDecoder
│   └── cvae.py                   # ConditionalVAE & explicit reparameterization trick
├── training/
│   ├── __init__.py
│   ├── train_classifier.py       # CNN training/validation loop, checkpointing, TensorBoard
│   ├── train_generator.py        # CVAE training/validation loop, fixed-latent samples, collapse monitor
│   └── losses.py                 # Separated BCE reconstruction loss & analytical KL divergence
├── inference/
│   ├── __init__.py
│   ├── recognizer.py             # DigitRecognizer inference wrapper
│   ├── generator.py              # DigitGenerator (single digit, multi-digit sequences, latent tools)
│   └── pipeline.py               # HandwritingPipeline (recognition -> generation -> verification)
├── evaluation/
│   ├── __init__.py
│   ├── evaluate_classifier.py    # Test accuracy, confusion matrix, per-class P/R/F1 reports
│   ├── evaluate_generator.py     # ELBO, frozen CNN agreement (100 samples/digit), pairwise diversity
│   └── visualize_latent.py       # Latent interpolations, dimension traversals, sequence comparisons
├── utils/
│   ├── __init__.py
│   ├── device.py                 # Auto device detection (CUDA -> Apple Silicon MPS -> CPU)
│   ├── checkpoint.py             # Portable cross-device checkpoint saving and resuming
│   ├── visualization.py          # Matplotlib & PIL grid/plot helpers
│   └── seed.py                   # Reproducible seeding across Python, NumPy, and PyTorch
├── tests/
│   ├── test_classifier.py
│   ├── test_cvae.py
│   ├── test_losses.py
│   ├── test_preprocessing.py
│   └── test_inference.py
├── checkpoints/                  # Saved model checkpoints (gitignored)
├── datasets/                     # Cached MNIST dataset files (gitignored)
├── outputs/                      # Training curves, sample grids, evaluation reports (gitignored)
└── logs/                         # TensorBoard event logs (gitignored)
```

---

## 2. Installation & Virtual Environment Setup

### Prerequisites
- **Python 3.11+**
- macOS (Apple Silicon MPS or CPU), Linux (NVIDIA CUDA or CPU), or Windows

### Step-by-Step Setup

```bash
# 1. Create an isolated Python virtual environment
python3 -m venv .venv

# 2. Activate the virtual environment
# On macOS / Linux:
source .venv/bin/activate
# On Windows (PowerShell):
# .venv\Scripts\Activate.ps1

# 3. Upgrade pip and install dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

### Hardware Acceleration Priority
All training, evaluation, and inference modules automatically detect and prioritize compute devices in the order:
1. **CUDA** (`torch.cuda.is_available()`)
2. **Apple Silicon MPS** (`torch.backends.mps.is_available()`)
3. **CPU** (`cpu`)

You can override the device on any CLI command using `--device cuda`, `--device mps`, or `--device cpu`.

---

## 3. Dataset & Preprocessing Pipeline

### MNIST Dataset Specification
The system uses the canonical **MNIST** database via `torchvision.datasets.MNIST`:
- **Original Training Set:** $60,000$ images, split reproducibly (using a seeded `torch.Generator`) into:
  - **Training Split:** $55,000$ images
  - **Validation Split:** $5,000$ images (used for checkpoint selection and early overfit/collapse monitoring)
- **Test Set:** $10,000$ images (held out strictly for final evaluation)
- **Format:** $28 \times 28$ single-channel grayscale images normalized to $[0.0, 1.0]$ across $10$ classes ($0\text{--}9$).

### User-Drawn & Uploaded Image Preprocessing (`data/preprocessing.py`)
Raw images drawn on a canvas or photographed on paper differ substantially from MNIST digits. To prevent train/inference distribution shift, `preprocess_digit_image()` replicates the original NIST normalization pipeline:

1. **Transparency & Grayscale Conversion:** Extracts RGB/L channels and resolves alpha transparency (compositing dark strokes over white or light strokes over black).
2. **Background Polarity Detection & Correction:** Inspects image border pixels (and global median) to estimate the background intensity. If the background is bright ($> 0.5$, e.g., black ink on white paper), pixel intensities are inverted ($I \leftarrow 1 - I$) so foreground strokes are always bright ($\approx 1.0$) on a black background ($0.0$).
3. **Blank Input Rejection:** Rejects empty canvases or uniform images whose foreground pixel fraction or dynamic range falls below threshold, raising a descriptive `ValueError`.
4. **Tight Whitespace Cropping:** Computes the bounding box $[r_{\min}, r_{\max}] \times [c_{\min}, c_{\max}]$ of active ink pixels ($\ge 0.08$).
5. **Aspect-Ratio-Preserving $20 \times 20$ Fit:** Resizes the cropped digit so its longer side equals $20$ pixels while scaling the shorter side proportionally.
6. **Center-of-Mass Alignment on $28 \times 28$ Canvas:** Computes the intensity-weighted center of mass $(r_{\text{com}}, c_{\text{com}})$:
   $$r_{\text{com}} = \frac{\sum_{r,c} r \cdot I(r, c)}{\sum_{r,c} I(r, c)}, \quad c_{\text{com}} = \frac{\sum_{r,c} c \cdot I(r, c)}{\sum_{r,c} I(r, c)}$$
   and translates the $20 \times 20$ box so $(r_{\text{com}}, c_{\text{com}})$ aligns with the geometric center $(13.5, 13.5)$ of the $28 \times 28$ canvas while preserving at least a 2-pixel black border.

---

## 4. Why a Classification CNN Cannot Simply Be Reversed

A natural question when building a bidirectional system is: *"Why can't we run the classification CNN backward from a one-hot class vector $[0, \dots, 1, \dots, 0]^\top \in \mathbb{R}^{10}$ to produce a $28 \times 28$ image?"*

1. **Many-to-One Information Collapse (Non-Invertibility):**
   A classifier learns a discriminative mapping $f_\theta: \mathbb{R}^{1 \times 28 \times 28} \rightarrow \Delta^9$. Its explicit objective is **invariance** to handwriting style: whether a `"7"` is written with a thick stroke, a $15^\circ$ rightward slant, or a horizontal crossbar, the classifier must map all of those variations to the *exact same* output vector $e_7$. Once stylistic information is discarded, a single point $e_7$ does not contain the information needed to reconstruct a specific handwriting style.
2. **Non-Invertible Operations (`MaxPool2d` and `ReLU`):**
   - `MaxPool2d(2)` keeps only the maximum value in each $2 \times 2$ window, discarding $75\%$ of spatial activations and their exact coordinates.
   - `ReLU(x) = max(0, x)` maps all negative pre-activations to $0$, destroying their magnitudes.
3. **How the Conditional VAE (CVAE) Solves This:**
   Instead of trying to invert a deterministic classifier, the CVAE decomposes a handwritten digit into two complementary variables:
   - **Discrete Class Identity ($\mathbf{y} \in \{0, 1\}^{10}$):** Specifies *which* digit ($0\text{--}9$) to draw.
   - **Continuous Latent Vector ($\mathbf{z} \in \mathbb{R}^{32}$):** Captures the continuous variations in *how* the digit is drawn (stroke thickness, slant, width, loop roundness).
   During generation, sampling $\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ supplies the missing stylistic degrees of freedom, allowing the decoder $p_\theta(\mathbf{x} \mid \mathbf{z}, \mathbf{y})$ to map a single digit label to infinitely many realistic handwritten realizations.

---

## 5. Mathematical & Architectural Foundations

### 5.1 Convolutional & Transposed Convolutional Layers

#### Standard 2D Convolution (`nn.Conv2d`)
Slides a bank of $C_{\text{out}}$ learnable filters of shape $(C_{\text{in}}, k, k)$ across an input feature map. For input spatial height/width $H_{\text{in}}$, kernel size $k$, stride $s$, and padding $p$, the output spatial dimension is:
$$H_{\text{out}} = \left\lfloor \frac{H_{\text{in}} + 2p - k}{s} \right\rfloor + 1$$
- In our **CNN Classifier**, `kernel_size=3, stride=1, padding=1` preserves spatial dimensions ($28 \rightarrow 28$ and $14 \rightarrow 14$), while `MaxPool2d(2)` halves them ($28 \rightarrow 14 \rightarrow 7$).
- In our **CVAE Encoder**, strided convolutions (`kernel_size=4, stride=2, padding=1`) learn to downsample directly without pooling:
  $$H_{\text{out}} = \left\lfloor \frac{28 + 2(1) - 4}{2} \right\rfloor + 1 = 14, \quad \left\lfloor \frac{14 + 2(1) - 4}{2} \right\rfloor + 1 = 7$$

#### Transposed 2D Convolution (`nn.ConvTranspose2d`)
Performs learnable spatial upsampling by associating each input activation with a $(k \times k)$ kernel footprint spaced by stride $s$ in the output tensor. The output spatial dimension is:
$$H_{\text{out}} = (H_{\text{in}} - 1)s - 2p + k$$
- In our **CVAE Decoder**, two layers with `kernel_size=4, stride=2, padding=1` double the spatial resolution at each stage without checkerboard artifacts:
  - Stage 1: $(7 - 1)\times 2 - 2(1) + 4 = 12 - 2 + 4 = 14$
  - Stage 2: $(14 - 1)\times 2 - 2(1) + 4 = 26 - 2 + 4 = 28$

---

### 5.2 CNN Classifier Architecture & Tensor Shapes

Implemented in `models/classifier.py` (`DigitClassifierCNN`):

| Step | Layer / Operation | Configuration | Input Tensor Shape | Output Tensor Shape |
| :--- | :--- | :--- | :--- | :--- |
| 0 | Input Image | Normalized grayscale in $[0, 1]$ | $(B, 1, 28, 28)$ | $(B, 1, 28, 28)$ |
| 1 | `Conv2d` + `ReLU` | $1 \rightarrow 32$, $k=3, s=1, p=1$ | $(B, 1, 28, 28)$ | $(B, 32, 28, 28)$ |
| 2 | `MaxPool2d` | $k=2, s=2$ | $(B, 32, 28, 28)$ | $(B, 32, 14, 14)$ |
| 3 | `Conv2d` + `ReLU` | $32 \rightarrow 64$, $k=3, s=1, p=1$ | $(B, 32, 14, 14)$ | $(B, 64, 14, 14)$ |
| 4 | `MaxPool2d` | $k=2, s=2$ | $(B, 64, 14, 14)$ | $(B, 64, 7, 7)$ |
| 5 | `Flatten` | $64 \times 7 \times 7 = 3136$ | $(B, 64, 7, 7)$ | $(B, 3136)$ |
| 6 | `Linear` + `ReLU` | $3136 \rightarrow 128$ | $(B, 3136)$ | $(B, 128)$ |
| 7 | `Dropout` | $p = 0.3$ (active only in `train()`) | $(B, 128)$ | $(B, 128)$ |
| 8 | `Linear` (Logits) | $128 \rightarrow 10$ | $(B, 128)$ | $(B, 10)$ |
| 9 | `Softmax` (Inference) | `torch.softmax(logits, dim=-1)` | $(B, 10)$ | $(B, 10)$ |

---

### 5.3 CVAE Architecture & Tensor Shapes

Implemented modularly across `models/encoder.py` (`CVAEEncoder`), `models/decoder.py` (`CVAEDecoder`), and `models/cvae.py` (`ConditionalVAE`).

#### A. Encoder: $q_\phi(\mathbf{z} \mid \mathbf{x}, \mathbf{y})$

| Step | Layer / Operation | Configuration | Input Tensor Shape | Output Tensor Shape |
| :--- | :--- | :--- | :--- | :--- |
| 0 | Inputs | Image $\mathbf{x}$, One-Hot Label $\mathbf{y}$ | $(B, 1, 28, 28)$, $(B, 10)$ | — |
| 1 | `Conv2d` + `ReLU` | $1 \rightarrow 32$, $k=4, s=2, p=1$ | $(B, 1, 28, 28)$ | $(B, 32, 14, 14)$ |
| 2 | `Conv2d` + `ReLU` | $32 \rightarrow 64$, $k=4, s=2, p=1$ | $(B, 32, 14, 14)$ | $(B, 64, 7, 7)$ |
| 3 | `Flatten` | $64 \times 7 \times 7 = 3136$ | $(B, 64, 7, 7)$ | $(B, 3136)$ |
| 4 | `torch.cat` | Concatenate flattened features + $\mathbf{y}$ | $(B, 3136), (B, 10)$ | $(B, 3146)$ |
| 5 | `Linear` + `ReLU` | $3146 \rightarrow 256$ | $(B, 3146)$ | $(B, 256)$ |
| 6a | `fc_mu` (`Linear`) | $256 \rightarrow 32$ ($\boldsymbol{\mu}$) | $(B, 256)$ | $(B, 32)$ |
| 6b | `fc_logvar` (`Linear`) | $256 \rightarrow 32$ ($\log \boldsymbol{\sigma}^2$) | $(B, 256)$ | $(B, 32)$ |

#### B. Reparameterization Sampling

| Step | Operation | Formula | Input Tensor Shapes | Output Tensor Shape |
| :--- | :--- | :--- | :--- | :--- |
| 7 | `reparameterize` | $\mathbf{z} = \boldsymbol{\mu} + \boldsymbol{\epsilon} \odot \exp(0.5 \cdot \text{logvar})$ | $(B, 32), (B, 32)$ | $(B, 32)$ |

#### C. Decoder: $p_\theta(\mathbf{x} \mid \mathbf{z}, \mathbf{y})$

| Step | Layer / Operation | Configuration | Input Tensor Shape | Output Tensor Shape |
| :--- | :--- | :--- | :--- | :--- |
| 8 | `torch.cat` | Concatenate latent $\mathbf{z}$ + one-hot $\mathbf{y}$ | $(B, 32), (B, 10)$ | $(B, 42)$ |
| 9 | `Linear` + `ReLU` | $42 \rightarrow 256$ | $(B, 42)$ | $(B, 256)$ |
| 10 | `Linear` + `ReLU` | $256 \rightarrow 3136$ ($64 \times 7 \times 7$) | $(B, 256)$ | $(B, 3136)$ |
| 11 | `Reshape` (`view`) | Unflatten to 2D spatial feature maps | $(B, 3136)$ | $(B, 64, 7, 7)$ |
| 12 | `ConvTranspose2d` + `ReLU` | $64 \rightarrow 32$, $k=4, s=2, p=1$ | $(B, 64, 7, 7)$ | $(B, 32, 14, 14)$ |
| 13 | `ConvTranspose2d` + `Sigmoid` | $32 \rightarrow 1$, $k=4, s=2, p=1$ | $(B, 32, 14, 14)$ | $(B, 1, 28, 28)$ |

---

### 5.4 Conditional Generation

In an unconditional VAE, the latent vector $\mathbf{z}$ must encode **both** digit identity ($0\text{--}9$) and handwriting style, making it impossible to request a specific digit without searching the latent space.

In a **Conditional VAE (CVAE)**, both the encoder and decoder are conditioned on the one-hot encoded class label $\mathbf{y} \in \{0, 1\}^{10}$:
- Because the decoder already knows the requested class $\mathbf{y}$, the KL penalty encourages the latent vector $\mathbf{z}$ to remain independent of class identity ($p(\mathbf{z} \mid \mathbf{y}) = \mathcal{N}(\mathbf{0}, \mathbf{I})$) and instead use its $32$ dimensions to encode **intra-class variations** (slant, stroke thickness, loop shape, aspect ratio).
- At inference time, the encoder is discarded: generating new digits requires only `CVAEDecoder`, a one-hot digit label $\mathbf{y}$, and $\mathbf{z} \sim \mathcal{N}(\mathbf{0}, T^2 \mathbf{I})$.

---

### 5.5 The Reparameterization Trick

During training, the decoder takes a sample $\mathbf{z}$ drawn from the encoder's predicted Gaussian distribution $\mathcal{N}(\boldsymbol{\mu}, \text{diag}(\boldsymbol{\sigma}^2))$. If we sampled directly via a stochastic node $\mathbf{z} \sim \mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\sigma}^2)$, gradients from the reconstruction loss could not flow back through the random sampling operation to update the encoder weights $\phi$.

The **reparameterization trick** expresses $\mathbf{z}$ as a deterministic, differentiable transformation of $(\boldsymbol{\mu}, \text{logvar})$ and an auxiliary parameter-free noise variable $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$:

$$\boldsymbol{\sigma} = \exp\left(\frac{1}{2} \text{logvar}\right), \quad \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}), \quad \mathbf{z} = \boldsymbol{\mu} + \boldsymbol{\epsilon} \odot \boldsymbol{\sigma}$$

Now partial derivatives with respect to the encoder outputs are well-defined:
$$\frac{\partial \mathbf{z}}{\partial \boldsymbol{\mu}} = \mathbf{1}, \qquad \frac{\partial \mathbf{z}}{\partial (\text{logvar})} = \frac{1}{2} \boldsymbol{\epsilon} \odot \exp\left(\frac{1}{2} \text{logvar}\right)$$

*(Why predict $\text{logvar} = \log \sigma^2$ instead of $\sigma$ directly? Standard deviation $\sigma$ must be strictly positive, whereas a linear layer outputs unconstrained real numbers $(-\infty, +\infty)$. Predicting $\log \sigma^2 \in \mathbb{R}$ and exponentiating guarantees $\sigma = \exp(0.5 \cdot \text{logvar}) > 0$ everywhere.)*

---

### 5.6 Latent Space Geometry

- **Prior Regularization:** The KL divergence pulls every posterior $q_\phi(\mathbf{z} \mid \mathbf{x}, \mathbf{y})$ toward the unit Gaussian ball $\mathcal{N}(\mathbf{0}, \mathbf{I})$, eliminating "dead zones" between training encodings so that convex combinations of latent points decode into valid digits.
- **Temperature Scaling ($T$):** Sampling $\mathbf{z} \sim \mathcal{N}(\mathbf{0}, T^2 \mathbf{I})$ controls the trade-off between **typicality** and **diversity**:
  - $T < 1.0$ concentrates samples near the mean $\mathbf{0}$, yielding clean, canonical digit prototypes.
  - $T = 1.0$ samples from the exact training prior.
  - $T > 1.0$ explores the tails of the distribution, producing more unusual handwriting styles.
- **Linear Interpolation:** Given two latent vectors $\mathbf{z}_{\text{start}}$ and $\mathbf{z}_{\text{end}}$ and a constant digit label $\mathbf{y}$:
  $$\mathbf{z}_t = (1 - t)\mathbf{z}_{\text{start}} + t\mathbf{z}_{\text{end}}, \quad t \in [0, 1]$$
  produces a smooth morphological transition between two distinct handwriting styles.

---

### 5.7 Mathematical Breakdown of Loss Functions

#### 1. CNN Classifier Loss (`nn.CrossEntropyLoss`)
Given raw logits $\mathbf{s} \in \mathbb{R}^{10}$ and ground-truth class $y \in \{0, \dots, 9\}$:
$$\mathcal{L}_{\text{CE}}(\mathbf{s}, y) = -\log \frac{\exp(s_y)}{\sum_{c=0}^{9} \exp(s_c)}$$

#### 2. CVAE Objective ($\beta$-ELBO Loss in `training/losses.py`)
Maximizing the Evidence Lower Bound (ELBO) on the conditional log-likelihood $\log p_\theta(\mathbf{x} \mid \mathbf{y})$ is equivalent to minimizing:
$$\mathcal{L}_{\text{CVAE}}(\theta, \phi; \mathbf{x}, \mathbf{y}) = \mathcal{L}_{\text{recon}}(\mathbf{x}, \hat{\mathbf{x}}) + \beta \cdot D_{\text{KL}}\!\left(q_\phi(\mathbf{z} \mid \mathbf{x}, \mathbf{y}) \,\|\, \mathcal{N}(\mathbf{0}, \mathbf{I})\right)$$

- **Reconstruction Loss (Pixel-Summed Binary Cross-Entropy):**
  Treating normalized pixel intensities $x_{b,i} \in [0, 1]$ and decoder Sigmoid outputs $\hat{x}_{b,i} \in (0, 1)$ across all $P = 28 \times 28 = 784$ pixels and batch size $B$:
  $$\mathcal{L}_{\text{recon}} = -\frac{1}{B} \sum_{b=1}^{B} \sum_{i=1}^{784} \left[ x_{b,i} \log \hat{x}_{b,i} + (1 - x_{b,i}) \log(1 - \hat{x}_{b,i}) \right]$$

- **KL Divergence (Analytical Closed Form):**
  For diagonal Gaussian $q_\phi(\mathbf{z} \mid \mathbf{x}, \mathbf{y}) = \mathcal{N}(\boldsymbol{\mu}, \text{diag}(\boldsymbol{\sigma}^2))$ and standard normal prior $p(\mathbf{z}) = \mathcal{N}(\mathbf{0}, \mathbf{I})$ over $D = 32$ latent dimensions:
  $$\mathcal{L}_{\text{KL}} = -\frac{1}{2B} \sum_{b=1}^{B} \sum_{d=1}^{D} \left( 1 + \text{logvar}_{b,d} - \mu_{b,d}^2 - \exp(\text{logvar}_{b,d}) \right)$$

- **Role of $\beta$ and Posterior Collapse:**
  When $\beta = 1.0$, the objective equals the exact variational lower bound. If $\beta$ is set too large, the model may suffer **posterior collapse** ($\mathcal{L}_{\text{KL}} \rightarrow 0$), where the encoder sets $\boldsymbol{\mu} \approx \mathbf{0}, \text{logvar} \approx \mathbf{0}$ and the decoder ignores $\mathbf{z}$, outputting a single blurry average template per class. Our training loop explicitly monitors validation KL divergence after every epoch and warns if it drops below threshold.

---

## 6. Command-Line Interface & Training Instructions

```bash
# Train the CNN Classifier (default: 10 epochs, batch_size=64, lr=0.001)
python -m training.train_classifier

# Train the CVAE Generator (default: 30 epochs, batch_size=128, lr=0.001, latent_dim=32, beta=1.0)
python -m training.train_generator

# Evaluate the CNN Classifier on train, validation, and 10,000-sample test splits
python -m evaluation.evaluate_classifier

# Evaluate the CVAE Generator (ELBO + 100 samples/digit classified by frozen CNN + pairwise diversity)
python -m evaluation.evaluate_generator

# Generate latent space interpolations, dimension traversals, and sequence comparisons
python -m evaluation.visualize_latent

# Launch the interactive 4-tab Gradio web application
python app.py

# Run the complete unit test suite
python -m pytest

# Launch TensorBoard to inspect training curves
tensorboard --logdir logs
```

### CLI Parameter Overrides

Both training scripts support full command-line customization and resumable checkpoints:

```bash
# Custom CNN training or resuming from a saved checkpoint
python -m training.train_classifier \
    --epochs 15 \
    --lr 0.0005 \
    --batch-size 64 \
    --device auto \
    --seed 42 \
    --checkpoint-path checkpoints/classifier_best.pt \
    --resume checkpoints/classifier_best_last.pt

# Custom CVAE training with configurable latent dimension and beta
python -m training.train_generator \
    --epochs 30 \
    --lr 0.001 \
    --batch-size 128 \
    --latent-dim 32 \
    --beta 1.0 \
    --device auto \
    --seed 42 \
    --checkpoint-path checkpoints/cvae_best.pt
```

---

## 7. Python Inference API Examples

### 7.1 Handwritten Digit Recognition (`DigitRecognizer`)

```python
from inference.recognizer import DigitRecognizer

recognizer = DigitRecognizer("checkpoints/classifier_best.pt")
result = recognizer.predict("path/to/handwritten_digit.png")

print(f"Predicted Digit: {result.digit}")
print(f"Confidence:      {result.confidence * 100:.2f}%")
print(f"Probabilities:   {result.probabilities}")
result.preprocessed_image.save("outputs/preprocessed_28x28.png")
```

### 7.2 Conditional Digit Generation (`DigitGenerator`)

```python
from inference.generator import DigitGenerator

generator = DigitGenerator("checkpoints/cvae_best.pt")

images = generator.generate(
    digit=7,
    count=16,
    temperature=1.0,
    seed=42,
)

# Export individual PNGs or a combined grid
images.save_individual("outputs/generated_7s/")
images.save_grid("outputs/generated_7s_grid.png", nrow=4, scale=3)
```

### 7.3 Recognition-to-Generation Pipeline (`HandwritingPipeline`)

```python
from inference.pipeline import HandwritingPipeline

pipeline = HandwritingPipeline(
    classifier_checkpoint="checkpoints/classifier_best.pt",
    cvae_checkpoint="checkpoints/cvae_best.pt",
)

output = pipeline.run(image="path/to/handwritten_digit.png", count=10, seed=42)
print(f"Input Recognized As: {output.recognition.digit} ({output.recognition.confidence * 100:.2f}%)")
print(f"Generator Agreement: {output.agreement_rate * 100:.1f}%")
for idx, ev in enumerate(output.evaluations):
    print(f"  Variation #{idx}: CNN predicted {ev.predicted_digit} ({ev.confidence * 100:.1f}%)")
```

### 7.4 Multi-Digit Sequence Generation & Latent Space Interpolation

```python
from inference.generator import DigitGenerator

generator = DigitGenerator("checkpoints/cvae_best.pt")

# Multi-digit sequence generation (leading zeros and spaces preserved)
sequence_img = generator.generate_sequence(
    text="2026",
    spacing=4,
    temperature=1.0,
    seed=42,
    shared_latent=False,
    output_height=64,
    output_path="outputs/sequence_2026.png",
)

# Linear latent space interpolation between two seeds
interpolation = generator.interpolate(
    digit=5,
    steps=10,
    seed_start=42,
    seed_end=100,
)
interpolation.save_grid("outputs/interpolation_5.png", nrow=10, scale=3)
```

---

## 8. Evaluation Methodology & Measured Performance

### Measured CNN Classifier Performance (10 Epochs on MNIST)
Evaluated via `python -m evaluation.evaluate_classifier` on the $10,000$-image MNIST test set:

| Split | Cross-Entropy Loss | Classification Accuracy | Target Criteria |
| :--- | :---: | :---: | :---: |
| **Training ($55,000$)** | `0.0075` | **99.76%** | — |
| **Validation ($5,000$)** | `0.0370` | **99.14%** | — |
| **Test ($10,000$)** | `0.0299` | **99.11%** | $\ge 99.0\%$ (**Met**) |

- **Macro Precision:** `99.11%` | **Macro Recall:** `99.11%` | **Macro F1 Score:** `99.10%`
- Full per-class Precision/Recall/F1 table and $10 \times 10$ confusion matrix are saved to `outputs/classifier/evaluation_report.txt`, `outputs/classifier/evaluation_metrics.json`, and `outputs/classifier/confusion_matrix.png`.

### Measured CVAE Generator Performance (30 Epochs on MNIST)
Evaluated via `python -m evaluation.evaluate_generator` across $100$ generated samples per digit ($1,000$ total samples at $T = 1.0$):

| Metric | Measured Value | Target Criteria |
| :--- | :---: | :---: |
| **Validation Total ELBO Loss** | `93.96` (`Recon: 75.74`, `KL: 18.22 nats`) | No posterior collapse |
| **Test Total ELBO Loss** | `93.33` (`Recon: 75.25`, `KL: 18.09 nats`) | — |
| **Overall Frozen CNN Agreement** | **97.80%** ($978 / 1,000$) | $\ge 95.0\%$ (**Met**) |
| **Per-Class Agreement Range** | **95.00% – 100.00%** across all digits $0\text{--}9$ | All 10 digits supported |
| **Mean Classifier Confidence** | **98.46%** | — |
| **Mean Intra-Class Pairwise L2 Distance** | **7.710** (Mean L1 per-pixel diff: `0.1243`) | Distinct visual variations |

### Limitations of Generative Evaluation Metrics
1. **Why Classifier Agreement Alone Is Insufficient:** A generator suffering from *mode collapse*—emitting the exact same canonical digit template repeatedly—could achieve $100\%$ classifier agreement and near-$100\%$ classifier confidence while failing completely to model handwriting diversity.
2. **Why Pairwise Pixel Distance Complements Agreement:** Measuring the average pairwise Euclidean ($L_2$) and $L_1$ pixel distance across generated samples within each class verifies that latent sampling produces genuinely distinct images. However, pixel distance alone cannot distinguish stylistic variation from random noise, so both metrics must be interpreted together with held-out ELBO loss and visual sample grids.

---

## 9. Interactive Gradio Application

Launch the web interface locally with:

```bash
python app.py
```

Then open `http://127.0.0.1:7860` in your browser. The interface provides four focused tabs:
- **Tab 1 — Recognize:** Interactive drawing canvas, image upload, original vs. $28 \times 28$ center-of-mass preprocessed preview, large predicted digit, confidence percentage, and 10-class probability distribution bar chart.
- **Tab 2 — Generate:** Digit selector ($0\text{--}9$), variation count slider, temperature slider, optional seed input, generated gallery, and one-click downloads for both the complete PNG grid and a ZIP archive of individual PNG files.
- **Tab 3 — Pipeline:** End-to-end drawing/upload $\rightarrow$ CNN classification $\rightarrow$ conditional CVAE variation synthesis $\rightarrow$ per-variation CNN re-classification with predicted class and confidence displayed beneath each generated image.
- **Tab 4 — Explore:**
  - Multi-digit numerical sequence generator with character spacing, resolution, shared vs. independent latent vector toggle, and subtle rotation/alignment/scale variation controls.
  - Linear latent space interpolation strip generator between configurable endpoint seeds.
  - Individual latent dimension explorer with interactive sliders for $z_0 \dots z_7$ and a full $-3.0 \rightarrow +3.0$ dimension traversal strip.

---

## 10. Troubleshooting

- **`Checkpoint not found at 'checkpoints/classifier_best.pt'`:**
  Run `python -m training.train_classifier` and `python -m training.train_generator` before launching `app.py` or running the evaluation scripts.
- **`Input image appears to be blank` error in the UI:**
  Ensure your stroke has sufficient contrast and size on the drawing canvas, or clear the upload widget if an empty image is attached.
- **Slow training on CPU:**
  On Apple Silicon Macs, ensure you are using an `arm64` Python installation so PyTorch detects `Apple Silicon MPS` automatically (`python -c "import torch; print(torch.backends.mps.is_available())"`).
- **Port 7860 already in use:**
  Launch `app.py` on an alternative port with `python app.py --port 7861`.

---

## 11. Current Limitations

- **Digits Only ($0\text{--}9$):** The current MVP is trained exclusively on MNIST numerical digits and does not yet recognize or generate letters or punctuation.
- **Single-Digit Segmentation Assumption:** The recognition tab expects a single handwritten digit per canvas/image rather than performing multi-digit bounding-box segmentation on a full page.
- **Entangled Latent Dimensions:** In a standard $\beta$-CVAE without explicit style supervision, individual coordinates $z_i$ are not guaranteed to correspond one-to-one with human-named attributes (such as slant or stroke width), and sharing a single latent vector $\mathbf{z}$ across different digit classes (`shared_latent=True`) is an exploratory baseline rather than a guarantee of writer-consistent typography.
- **$28 \times 28$ Native Resolution:** The decoder outputs $28 \times 28$ grayscale rasters, which have softer edges than high-resolution vector strokes.

---

## 12. Future Development Roadmap

The codebase is modularized via `config.py` and parameterized class counts (`num_classes`, `image_size`, `latent_dim`) to support incremental expansion toward full personalized handwriting synthesis:

1. **EMNIST & Full Character Set Expansion:** Extend `num_classes` from $10$ to $62+$ to cover uppercase letters (`A–Z`), lowercase letters (`a–z`), and punctuation.
2. **Content & Style Disentanglement:** Introduce dedicated writer style encoders $E_{\text{style}}(\mathbf{x}_{\text{ref}})$ separated from character class embeddings to enable few-shot handwriting personalization from a few user samples.
3. **Expressive Generative Backbones:** Add Conditional GANs, Conditional Denoising Diffusion Probabilistic Models (DDPMs), and classifier-guided training for sharper, higher-resolution stroke fidelity.
4. **Word-, Sentence-, and Page-Level Generation:** Transition from horizontal character concatenation to recurrent/transformer sequence models producing connected cursive handwriting and full-page layouts.
