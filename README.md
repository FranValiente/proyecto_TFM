# OCT Super-Resolution & Denoising with ESRGAN + CBAM Attention

> **Simultaneous super-resolution and speckle denoising of macular OCT images using an ESRGAN generator enhanced with CBAM (Convolutional Block Attention Module) attention.**
>
> Master's Thesis – Master's Degree in Artificial Intelligence, Escuela Politécnica Superior, Universidad de Alicante (June 2026)
> **Author:** Francisco José Valiente Tornel · **Supervisors:** Manuel Curado Navarro, José F. Vicent Francés

---

## Overview

Optical Coherence Tomography (OCT) is a key imaging technique in ophthalmology for diagnosing conditions such as macular hole, diabetic macular edema (DME), diabetic retinopathy and age-related macular degeneration (AMD). However, **speckle noise** and **limited spatial resolution** make it harder to see retinal interfaces and the fine microstructure of each layer.

This project proposes a **new architecture for simultaneous super-resolution and denoising (SRSN)** of OCT B-scans, based on **ESRGAN** with **CBAM attention modules** inserted at different points of the Generator. It also includes a systematic **ablation study** on where attention is most effective.

### Key contributions

- A complete **patch-trained pipeline**: dataset curation, noise-based filtering, synthetic speckle degradation, training, validation and testing.
- **First integration of CBAM into an ESRGAN for OCT super-resolution** (no previous work found in the literature).
- An **ablation study** covering patch size and number, RRDB depth, CBAM placement, data augmentation, upsampling mode and scale factor (×2 / ×4).
- **External generalization test** on two datasets that were not used for training (OCTDL and OCTID).
- **Explainability**: CBAM spatial attention maps and test-time-augmentation uncertainty maps.

### Main finding

> **Attention works better outside the RRDB trunk than inside it.**
> Placing CBAM at the start and end of the feature-extraction trunk (Config. 3) gives the best PSNR. Adding an intermediate CBAM (Config. 5) gives the best SSIM and LPIPS. Placing CBAM inside every RRDB (Config. 4) lowers all metrics.

---

## Architecture

The model follows the original ESRGAN (Wang et al., 2018):

- **Generator:** shallow conv → stack of **23 RRDB** blocks (3 RDBs each, 64 channels, residual scaling β = 0.2) → trunk conv → `UpsampleBlock`(s) → reconstruction convs. Output is clamped to [0, 1].
- **Discriminator:** VGG-style CNN with BatchNorm, trained as a **Relativistic average Discriminator** (RaGAN) that outputs logits.
- **CBAM:** channel attention (adaptive max/avg pooling + shared MLP) followed by spatial attention (channel-wise max/mean + 7×7 conv). It is plug-and-play anywhere in the trunk.

### Generator configurations

| Config | CBAM placement | Intent |
|---|---|---|
| Base | None | Original ESRGAN |
| Config. 1 | After `f_ext_conv1` (initial feature extraction) | Early refinement |
| Config. 2 | After `f_ext_conv2` (after RRDB trunk) | Late refinement |
| **Config. 3** | After `f_ext_conv1` **and** `f_ext_conv2` | Dual global attention |
| Config. 4 | Config. 3 + CBAM inside each RRDB (after dense blocks) | Integrated attention |
| Config. 5 | Config. 3 + one CBAM in the middle of the RRDB stack | Distributed global attention |

---

## Data

| Dataset | Images | Device | Resolution | Use |
|---|---|---|---|---|
| OCT-AND-EYE-FUNDUS-DATASET (Hughes Cano et al., 2022) | 1113 macular OCT | Spectralis (Heidelberg) | 573 × 1408 px (fixed) | Train / val / internal test |
| OCTDL (Kulyabin et al., 2023) | 2064 | Optovue Avanti RTVue XR | Variable | External test |
| OCTID (Gholami & Lakshminarayanan, 2019) | 572 | Cirrus HD-OCT | Variable | External test |

> Datasets are **not** included in this repository. Please download them from their original sources and follow their licenses.

### Ground-truth curation (noise estimation)

To build clean GT images, the noise level of each image is estimated with several descriptors:

- Shannon entropy of the grayscale histogram
- SNR (mean / std)
- Donoho–Johnstone MAD estimator on Daubechies (db1) diagonal wavelet coefficients: σ̂ = median(|c_D|) / 0.6745
- GLCM contrast and homogeneity (distance 1, angle 0°)

Images are filtered with **empirical, dataset-specific thresholds**, which were checked by visually inspecting random samples of 40 kept and 40 discarded images. The result was **363 clean GT images** from OCT-AND-EYE-FUNDUS-DATASET. The noisy images discarded from OCTDL, together with all of OCTID, form the external test set.

### LR–HR pair generation (patch-trained)

1. Images are loaded as single-channel `float32` and normalized to [0, 1].
2. **Random square HR patches** are cropped from each GT image (best setting: **10 patches of 256 × 256**).
3. The HR patch is **bicubically downsampled** by factor *s* (e.g. 256 → 64 for ×4).
4. **Synthetic speckle noise** is added: the modulus of a complex Gaussian variable (real and imaginary parts ~ N(0, σ²), **σ = 0.2**), followed by clipping to [0, 1].
5. The **70 / 15 / 15 split is done at the image level**, before patch extraction, to avoid data leakage.

---

## Training

**Losses:**

```
L_G = L_percep + λ · L_G^Ra + η · L_1        (λ = 0.005, η = 0.01)
```

- `L1` content loss
- Perceptual loss on **pre-activation VGG19 features** (ImageNet weights; grayscale input replicated to 3 channels and normalized with ImageNet mean/std; frozen VGG in eval mode)
- Relativistic adversarial loss built on `BCEWithLogitsLoss`, with **label smoothing** (0.9 / 0.1) on the Discriminator

**Phase 1 – Generator pre-training (L1 only):** Adam (lr 2e-4, β = (0.9, 0.999)), up to 50 epochs, MultiStepLR at epochs [25, 40], early stopping with patience 10.

**Phase 2 – Adversarial training:** Adam (G lr 1e-4, D lr 1e-5), up to 300 epochs, MultiStepLR at [50, 100, 130, 200], validation every 2 epochs, early stopping with patience 20. The **best checkpoint is selected by validation PSNR**.

**Other settings:** AMP (`autocast` + `GradScaler`), seed 42, batch size 24 (×4) / 8 (×2), Kaiming-normal init (a = 0.2) scaled by 0.1, nearest-neighbor upsampling. For ×2, Adam `eps = 1e-4` was needed in the GAN phase to avoid training collapse.

---

## Results

All results are on the internal test set. Ablation experiments use ×4.

### Patch size and number (×4, base ESRGAN, 1 + 1 epochs, A100)

| HR | LR | Patches/img | Time | VRAM pretrain | VRAM GAN |
|---|---|---|---|---|---|
| 128² | 32² | 8 | 3 min 23 s | 4.3 GB | 8.7 GB |
| 128² | 32² | 20 | 8 min 17 s | 4.4 GB | 8.8 GB |
| 192² | 48² | 14 | 6 min 19 s | 10.5 GB | 19.8 GB |
| **256²** | **64²** | **10** | 5 min 3 s | 15.8 GB | 31.8 GB |

256 × 256 patches cover the **full retinal thickness** and keep enough structure after degradation.

### Generator depth (×4, no attention)

| Config | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ |
|---|---|---|---|
| 16 RRDB | 28.566 | 0.7716 | 0.3434 |
| 23 RRDB | 28.931 | 0.7806 | 0.3452 |

### CBAM placement (×4, 23 RRDB)

| Config | Pretrain L1 | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ |
|---|---|---|---|---|
| Baseline | 0.0218 | 28.931 | 0.7806 | 0.3452 |
| Config. 1 | 0.0217 | 28.843 | 0.7945 | 0.3368 |
| Config. 2 | 0.0219 | 28.884 | 0.7788 | 0.3397 |
| **Config. 3** | 0.0216 | **29.095** | 0.7870 | 0.3297 |
| Config. 4 | 0.0218 | 28.388 | 0.7809 | 0.3489 |
| **Config. 5** | **0.0215** | 28.991 | **0.7955** | **0.3291** |

### Other ablations (on Config. 3, ×4)

| Variant | PSNR (dB) | SSIM | LPIPS |
|---|---|---|---|
| Config. 3 (reference) | 29.095 | 0.7870 | 0.3297 |
| + Data augmentation (h-flip, 5° rotation) | 28.648 | 0.7867 | 0.3469 |
| Bilinear upsampling | 28.152 | 0.7739 | 0.3478 |

Neither data augmentation nor bilinear upsampling improved the model.

### Scale factor ×2 (Config. 3)

| RRDB blocks | PSNR (dB) | SSIM | LPIPS |
|---|---|---|---|
| **23** | **30.821** | 0.8143 | **0.3070** |
| 16 | 30.780 | 0.8173 | 0.3329 |

### Proposed model

**ESRGAN (23 RRDB) + CBAM after `f_ext_conv1` and `f_ext_conv2` (Config. 3)**

| Scale | PSNR (dB) | SSIM | LPIPS |
|---|---|---|---|
| ×2 | 30.8 | 0.814 | 0.307 |
| ×4 | 29.1 | 0.787 | 0.330 |

These results are competitive with related work (e.g. they exceed the PSNR of the most similar ESRGAN-based OCT approach, Huang et al., 2019, at every scale). This work is also the only one in the comparison that evaluates on both an internal test set and two external datasets.

### Qualitative and explainability analysis

- **External test (OCTDL / OCTID):** Config. 3 gives the sharpest layer boundaries and the least over-smoothing. It best preserves the ganglion cell layer and the continuity of the external limiting membrane. Config. 4 is the weakest visually.
- **CBAM attention maps:** at ×4 attention focuses on **hyporeflective** layers, while at ×2 it focuses on **hyperreflective** layers.
- **Uncertainty maps** (test-time augmentation): the highest uncertainty is at the **vitreoretinal interface**, where speckle makes it hard to separate noise from tissue.

---

## Tech stack

- **Python 3.12**, **PyTorch 2.10 (CUDA 12.8)**, TorchMetrics 1.9
- `torchvision` (VGG19), `opencv-python`, `Pillow`, `numpy`
- `PyWavelets`, `scikit-image` (noise estimation)
- `matplotlib`, `tqdm`
- Trained on an **NVIDIA A100 40 GB** (Google Colab Pro)

---

## Repository structure

```
.
├── code/               # Notebook versions of the core modules
│   ├── dataset.ipynb
│   ├── losses.ipynb
│   └── model.ipynb
├── dataset.py          # Patch dataset, LR-HR pair generation, synthetic speckle noise, dataloaders
├── losses.py           # L1, VGG19 perceptual, relativistic adversarial, total Generator loss
├── model.py            # Generator (RRDB, UpsampleBlock), Discriminator, CBAM configurations
├── train.ipynb         # Generator pre-training + adversarial (GAN) training (parameter dict inside)
├── test.ipynb          # Internal test metrics + external-test inference (OCTDL / OCTID)
├── testXAI.ipynb       # Explainability: CBAM attention maps and uncertainty maps
└── README.md
```

## Usage

```bash
# 1. Install dependencies
pip install torch torchvision torchmetrics opencv-python pillow numpy pywavelets scikit-image matplotlib tqdm

# 2. Curate datasets and build the clean GT set
python preprocessing/noise_estimation.py

# 3. Train (edit the parameter dictionary in train.py: scale, n_rrdb, cbam_config, patch size...)
python train.py

# 4. Evaluate
python test.py
```

---

## Future work

- Expand the clean GT set and include more retinal pathologies.
- Explore additional SR evaluation metrics for more direct comparison with the literature.
- Evaluate self-attention / hybrid generators and U-Net discriminators.

## Citation

```bibtex
@mastersthesis{valiente2026octsr,
  author  = {Valiente Tornel, Francisco Jos{\'e}},
  title   = {Superresoluci{\'o}n y reducci{\'o}n de ruido de im{\'a}genes OCT mediante aprendizaje profundo con atenci{\'o}n CBAM},
  school  = {Universidad de Alicante, Escuela Polit{\'e}cnica Superior},
  type    = {Master's Thesis (M{\'a}ster en Inteligencia Artificial)},
  year    = {2026},
  month   = {June}
}
```

## Acknowledgements

Thanks to supervisors **Manuel Curado Navarro** and **José F. Vicent Francés**. The implementation builds on the original [ESRGAN](https://github.com/xinntao/ESRGAN) by Wang et al. (2018) and on CBAM by Woo et al. (2018).
