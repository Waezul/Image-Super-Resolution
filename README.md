# Image Super-Resolution (SRCNN) — PyTorch / Colab

This repository contains a complete **single-image super-resolution** pipeline built around **SRCNN (Super-Resolution Convolutional Neural Network)** implemented in **PyTorch**. The project trains on **T91** and evaluates on **Set5**, reporting **PSNR** on the **Y (luminance) channel** in YCbCr color space.

The included report (`docs/Image Super Resolution.pdf`) documents the methodology, design choices, results, and limitations.

## Repository contents

- `models/srcnn_actual_model.ipynb`: end-to-end SRCNN notebook (data prep → training → evaluation → inference)
- `models/srresnet_comparison.ipynb`: SRResNet comparison notebook (not fully trained due to compute limits)
- `docs/Image Super Resolution.pdf`: report/write-up (datasets, architecture, training setup, analysis)

## What happens in the SRCNN project (pipeline)

### 1) Problem setup

Given a low-resolution image, the goal is to reconstruct a sharper high-resolution image. Traditional interpolation (bicubic) is used as a baseline, but it often produces blurry edges and textures. SRCNN learns a mapping to restore high-frequency detail.

### 2) Data processing (how LR/HR pairs are made)

The pipeline follows the standard SRCNN setup:

- Start from a high-resolution (HR) image
- Downscale by a scale factor (e.g., \(3\times\)) using **bicubic**
- Upscale back to the original size using **bicubic** to create the network input (LR)
- Train the network to map **bicubic-upscaled LR → original HR**

The model is trained/evaluated on the **Y channel** (luminance), because human vision is most sensitive to luminance detail.

### 3) Dataset + patch extraction

- **Training dataset**: **T91** (91 natural images)
- **Evaluation dataset**: **Set5** (5 images)
- **Patch extraction**:
  - `PATCH_SIZE = 33`
  - `STRIDE = 14`
  - patches are stored in HDF5 for efficient training

The notebook creates/uses:

- `./processed_data/T91_x{SCALE}.h5` (training patches)
- `./processed_data/Set5_x{SCALE}.h5` (evaluation images)

These are generated artifacts and are intentionally ignored by git (see `.gitignore`).

### 4) SRCNN model architecture (3-layer CNN)

The implementation matches the classic SRCNN design (operating on a single Y channel):

- Conv1: \(9\times9\), **1 → 64**, ReLU (patch extraction)
- Conv2: \(5\times5\), **64 → 32**, ReLU (non-linear mapping)
- Conv3: \(5\times5\), **32 → 1**, linear (reconstruction)

Total parameters: **57,281**.

### 5) Training configuration

From the notebook/report:

- **Loss**: MSE (`nn.MSELoss()`)
- **Optimizer**: Adam with layer-specific learning rates
  - base LR `1e-4`
  - final reconstruction layer uses `1e-5` (i.e., `LEARNING_RATE * 0.1`)
- **Batch size**: 16
- **Epochs**: 50
- **Device**: CUDA if available (`cuda` / `cpu`)
- **Checkpoints**:
  - saves periodically under `./outputs/x{SCALE}/`
  - saves the best model as `./outputs/x3/best.pth` (when `SCALE = 3`)

### 6) Evaluation (PSNR)

PSNR is computed on normalized images (range \([0, 1]\)) on the Y channel:

\[
\text{PSNR} = 10 \cdot \log_{10}\left(\frac{1}{\text{MSE}}\right)
\]

**Reported result (Set5, \(3\times\))**:
- Average PSNR: **33.03 dB**

## How to run

### Option A: Google Colab (recommended)

The notebooks are written for **Google Colab** and mount Google Drive:

1. Open `models/srcnn_actual_model.ipynb` in Colab
2. Run the Drive mount cell
3. Ensure your dataset folders exist in Drive (or edit these variables in the notebook):
   - `GOOGLE_DRIVE_T91_PATH = '/content/drive/MyDrive/T91'`
   - `SET5_PATH = '/content/drive/MyDrive/Set5/original'`
4. Run the notebook top-to-bottom

### Option B: Local Python

Install dependencies:

```bash
pip install -r requirements.txt
```

Then run the notebooks locally (you will need to update the dataset paths since Drive mount won’t apply).

## Project limitations (observed)

The model is trained to correct **bicubic downscale → bicubic upscale** artifacts. When you feed real-world LR images that were degraded differently (noise/compression/unknown blur), outputs may remain blurry because the degradation pattern differs from training.

## Notes on SRResNet comparison

The project includes a comparison notebook for SRResNet, but full training was limited by available compute/time (as documented in the report). The focus of this repo is therefore a strong end-to-end SRCNN implementation and evaluation.
