# SWIFT-GAN: Evaluating Unpaired SAR-to-Optical Translation against Co-Registered Sentinel-1/2 Pairs

[![Framework](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

Code for the paper **"Evaluating unpaired SAR-to-optical translation against co-registered Sentinel-1/2 pairs, with a case study of fixed-phase amplitude modulation"** (under review at the *International Journal of Digital Earth*).

**Authors:** Kürşat Kömürcü, Vytautas Paura, Valentas Gruzauskas, Linas Petkevičius
*Artificial Intelligence Methods Lab, Institute of Computer Science, Vilnius University*

---

## Overview

Unpaired SAR-to-optical translation is usually evaluated without an aligned optical reference, so it is unclear whether a method preserves the scene geometry or only produces plausible optical texture. This repository contains:

1. **An evaluation protocol** that scores every method against a co-registered Sentinel-2 image acquired at most three days after or before the Sentinel-1 input. It adds identity and random-image reference rows, cluster-bootstrap confidence intervals, paired significance tests, learning curves, repeated test draws, a stratification by time gap, season, surface state and land cover, and a downstream land-cover test.
2. **SWIFT-GAN** (Spatially-Wavelet Integrated Fourier Transform GAN), a 3.5-million-parameter unpaired generator used as a case study. Its spectral transform blocks modulate the Fourier *amplitude* of the features while keeping their *phase* fixed (**phase-locking**).

Main findings on 2,000 co-registered test pairs:

- The method with the lowest FID is not the most faithful, two of eight methods barely translate, and a random real optical image already reaches an SSIM of 0.31.
- SWIFT-GAN has the lowest **LPIPS (0.521)**, significantly lower than that of every baseline, and the lowest **MAE (0.134)**, although its margin over QS-Attn (0.140) is not significant. Its FID is the third lowest.
- The ranking holds on same-day pairs and within every time-gap stratum, but every method fails under snow.
- Against **capacity-matched controls**, the Fourier blocks give a small gain over a convolutional block of the same size (significant in LPIPS) and a large gain over an attention block of the same size. Most of the difference to the model without the blocks is due to the parameters they add.
- A land-cover model trained on real optical images reaches a mean IoU of 0.54 on real images but at most 0.09 on any translation.

---

## Method

### Generator (3.54 M parameters)

| Stage | Description |
| :--- | :--- |
| **Wavelet downsampling** (×2) | One-level Haar transform per channel (LL, LH, HL, HH sub-bands), followed by a 1×1 projection. Unlike strided convolution, no information is discarded before the learned projection. |
| **Bottleneck** (64×64, 256 ch.) | Three transformer blocks with global multi-head self-attention, interleaved with two **Spectral Transform Blocks (STB)**. |
| **Decoder** | Two transposed convolutions and a 7×7 output convolution with `tanh`. |

**Spectral Transform Block.** For a feature map `h` with `F(h) = A·exp(iΦ)`:

- amplitude: `A' = A ⊙ σ(M(A))` (learned mask),
- phase: `Φ' = Φ + π·s·tanh(P(Re F, Im F))`, with a learnable gate `s` initialised to 0, so `|Φ' − Φ| ≤ π|s|`,
- output: `h + γ · IN(F⁻¹(A'·exp(iΦ')))`.

The bounded phase correction is included as an explicit test of whether any phase freedom is useful. It is not used: across all trained models the bound lies between 4.9° and 27.0° per frequency, and setting the correction to zero at inference changes SSIM, MAE, LPIPS, GSSIM and KID by at most 0.01, PSNR by 0.11 dB and FID by 0.3. The effective mechanism is amplitude modulation under a fixed phase.

Without the STBs the generator has 2.88 M parameters. The capacity-matched controls replace each STB by a block with the same number of parameters and the same residual output stage, but without a Fourier transform: a local convolutional block (1×1, depthwise 3×3, 1×1 convolution) or a global attention block (multi-head self-attention followed by an MLP).

### Discriminator

PatchGAN (four 4×4 convolutional stages with instance normalisation). The implementation contains an additional residual complex-valued gate. It has one weight per channel and in practice reduces to a per-channel scaling.

### Losses

| Loss | Weight | Description |
| :--- | :---: | :--- |
| Adversarial (LSGAN) | 1 | both directions |
| Cycle consistency (L1) | 10 | SAR→optical→SAR and optical→SAR→optical |
| Identity (L1) | 5 | |
| Phase consistency | 1 | L1 between **unit phasors** `F/|F|` of the input and its cycle reconstruction. This avoids the ±π wrap-around and undefined phase at zero amplitude. |
| Wavelet (optional) | 1 | L1 on Haar sub-bands of the cycle reconstruction (weights LL 2, LH 1, HL 1, HH 0.5) |
| CIELAB colour (optional) | 0.1 | matches mean and std of the CIELAB *a*, *b* channels of generated and real optical images |

The wavelet and colour losses do not improve the model in our evaluation; they set its operating point between fidelity and realism. Drop the colour loss when fidelity to the optical image matters most, and the wavelet loss when realism matters most.

---

## Dataset

Sentinel-1 and Sentinel-2 imagery for **181 areas of 20×20 km** in Lithuania, Latvia and Estonia, exported through Google Earth Engine (January 2024 – October 2025).

| | |
| :--- | :--- |
| **SAR input** | Sentinel-1 GRD, IW mode. 3-channel composite: **VV**, **VH**, **VH/VV ratio**. VV and VH are clipped to their 2nd–98th percentile and rescaled to [0, 1] per patch. |
| **Optical target** | Sentinel-2 L2A, RGB (B4, B3, B2) / 3000, clipped to [0, 1]. Patches with ≥ 10 % cloud, shadow or saturated pixels (SCL) are removed. |
| **Grid** | Both sensors exported on the same UTM grid at 10 m, so identical pixel windows cover identical ground areas. |
| **Training patches** | 256×256, non-overlapping: 702,242 SAR and 23,888 optical patches. |
| **Test set** | 2,000 co-registered SAR/optical patch pairs (\|Δt\| ≤ 3 days, < 5 % invalid pixels) from 14,011 acquisition pairs; the patches come from 149 areas. `evaluate_paired.py` writes the exact patch list to `paired_test_set.csv` (random seed 0). |

The processed dataset cannot be shared because of data-sharing restrictions. The Sentinel-1 and Sentinel-2 products from which it was derived are freely available from the [Copernicus programme](https://dataspace.copernicus.eu/). A subset covering the Vilnius region is available at [Zenodo](https://zenodo.org/records/18373534).

Expected layout, one folder per area, with both sensors on the same grid:

```
data/
├── Sentinel-1/<area_id>/S1A_IW_GRDH_1SDV_<date>_..._VV.tif   (+ _VH.tif)
└── Sentinel-2/<area_id>/<date>_..._<tile>_{B2,B3,B4,SCL}.tif
```

---

## Installation

```bash
git clone https://github.com/VU-AIML/SWIFT-GAN-Spatially-Wavelet-Integrated-Fourier-Transform-GAN-for-SAR-to-Optical-Image-Translation.git
cd SWIFT-GAN-Spatially-Wavelet-Integrated-Fourier-Transform-GAN-for-SAR-to-Optical-Image-Translation

conda create -n swiftgan python=3.12
conda activate swiftgan
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install rasterio tqdm numpy scipy matplotlib opencv-python-headless scikit-image lpips "torchmetrics[image]" torch-fidelity einops
```

---

## Usage

### 1. Training on Sentinel-1/2

Set `S1_ROOT` and `S2_ROOT` in `train.py`, then:

```bash
RUN_NAME=swift_gan python train.py
```

All settings can be overridden with environment variables. Ablations use the same script:

```bash
USE_FFT=false RUN_NAME=wo_stb       python train.py   # without spectral transform blocks
LAMBDA_WAVE=0 RUN_NAME=wo_wavelet   python train.py   # without wavelet loss
LAMBDA_STYLE=0 RUN_NAME=wo_lab      python train.py   # without CIELAB colour loss
```

Other variables: `BATCH_SIZE`, `NUM_EPOCHS`, `LR`, `LAMBDA_GAN`, `LAMBDA_CYCLE`, `LAMBDA_ID`, `LAMBDA_PHASE`. Checkpoints are written to `checkpoints_<RUN_NAME>/`, logs to `outputs_<RUN_NAME>/`. On SLURM, `run_ablations.sh` together with `run_configs.sh` trains all ablations as an array job.

Capacity-matched controls (same data, losses and settings; `--variant` is `stb`, `conv`, `attn` or `none`):

```bash
python train_control.py --variant conv --seed 0
python train_control.py --variant attn --seed 0
```

### 2. Evaluation on co-registered pairs

```bash
python evaluate_paired.py --max-days 3 --n-total 2000
```

The script pairs every Sentinel-1 acquisition with the Sentinel-2 scene of the same area acquired at most `--max-days` apart, samples cloud-free 256×256 windows and scores every model against the aligned optical image:

- **Fidelity:** SSIM, PSNR, MAE, LPIPS, GSSIM.
- **Realism:** FID, KID.
- **Reference rows:** *Identity* (SAR input as output) and *Random optical* (an unrelated real optical patch).
- **Phase switch-off:** the main model is also evaluated with its learned phase correction set to zero.

Outputs: `paired_test_set.csv` (the test patches) and `results_paired.csv`.

### 3. Uncertainty, stratification and further analyses

All scripts read the existing `paired_test_set.csv` and never rewrite it.

```bash
python evaluate_paired_perpatch.py        # per-patch metrics -> per_patch_metrics.csv
python build_patch_strata.py              # time gap, season, surface state (SCL), Esri land cover -> patch_strata.csv
python analyze_strata.py                  # cluster-bootstrap CIs, Wilcoxon tests, Kendall's tau per stratum
python r22_curves_draws.py --mode draws   # two further test draws (seeds 1 and 2)
python r22_curves_draws.py --mode curves  # learning curves: every fifth checkpoint of every method
python evaluate_controls_full.py --extra "Control conv ep15=<path>/netG_AB_ep15.pth:conv"   # capacity-matched controls
python evaluate_paired_rows.py --methods ITTR                                            # extra baseline rows
python downstream_lulc.py --prepare       # downstream land-cover test: training set (needs internet)
python downstream_lulc.py --run           # train the optical and SAR U-Nets and score all translations
```

### 4. Standard benchmarks

```bash
bash download_benchmarks.sh                                # horse2zebra, maps, summer2winter, cityscapes, AFHQ
BENCH_ROOT=benchmark_data/horse2zebra RUN_NAME=horse2zebra python train_benchmark.py
BENCH_ROOT=benchmark_data/maps RUN_NAME=maps SWAP_AB=1     python train_benchmark.py   # Map→Satellite
python evaluate_benchmarks_test.py                          # FID / KID / SSIM on the test splits
```

### 5. Inference on full scenes

Sliding-window translation of a Sentinel-1 GeoTIFF (set `VV_PATH`, `VH_PATH` and `CHECKPOINT_PATH` in `inference.py`):

```bash
python inference.py
```

### 6. Figures and timing

```bash
python make_phaselock_figure.py --n-rows 4     # with vs. without phase-locking on test pairs
python make_qualitative_figure.py              # comparison with all baselines
python measure_inference_speed.py              # parameters and ms per image (GPU)
python time_cpu.py                             # the same on the CPU
```

---

## Results

### Sentinel-1 → Sentinel-2 (2,000 co-registered test pairs)

| Method | SSIM ↑ | PSNR ↑ | MAE ↓ | LPIPS ↓ | GSSIM ↑ | FID ↓ | KID ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Identity (SAR input)* | 0.006 | 5.07 | 0.493 | 0.862 | 0.057 | 393.1 | 0.454 |
| *Random optical* | 0.307 | – | 0.144 | 0.568 | 0.177 | 0.0 | 0.000 |
| CycleGAN | 0.270 | 15.34 | 0.153 | 0.558 | **0.261** | **104.6** | **0.071** |
| CycleGAN-CBAM | 0.288 | 15.93 | 0.142 | 0.548 | 0.223 | 111.7 | 0.086 |
| CUT | 0.041 | 7.14 | 0.407 | 0.677 | 0.093 | 255.7 | 0.272 |
| SwinCUT | **0.337** | **16.49** | 0.150 | 0.553 | 0.246 | 207.5 | 0.207 |
| QS-Attn | 0.198 | 15.31 | 0.140 | 0.630 | 0.163 | 284.0 | 0.310 |
| ITTR | 0.091 | 8.82 | 0.301 | 0.657 | 0.133 | 243.9 | 0.241 |
| UNSB | 0.029 | 6.83 | 0.402 | 0.814 | 0.069 | 368.8 | 0.410 |
| **SWIFT-GAN** | 0.290 | 16.32 | **0.134** | **0.521** | 0.204 | 121.7 | 0.102 |
| ↳ no phase correction | 0.289 | 16.21 | 0.135 | 0.531 | 0.210 | 122.0 | 0.099 |
| ↳ w/o STB (2.88 M parameters) | 0.293 | 17.07 | 0.126 | 0.542 | 0.158 | 195.8 | 0.187 |
| ↳ w/o wavelet loss | 0.305 | 16.25 | 0.134 | 0.525 | 0.236 | 107.8 | 0.087 |
| ↳ w/o CIELAB colour loss | 0.403 | 18.09 | 0.108 | 0.491 | 0.234 | 131.9 | 0.115 |

Rows in italics are reference rows. The FID of *Random optical* is zero by construction, because it re-uses the reference patches. Bold: best among the compared methods. The confidence intervals of different methods overlap, because the error varies more between scenes than between methods, so differences are tested on paired patches (see the paper).

### Capacity-matched controls (all at epoch 15)

| Bottleneck block | Params (M) | SSIM ↑ | PSNR ↑ | MAE ↓ | LPIPS ↓ | GSSIM ↑ | FID ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| STB (SWIFT-GAN) | 3.54 | 0.290 | 16.32 | 0.134 | 0.521 | 0.204 | 121.7 |
| none (w/o STB) | 2.88 | 0.370 | 18.66 | 0.106 | 0.661 | 0.250 | 271.8 |
| convolutional control | 3.54 | 0.277 | 16.28 | 0.135 | 0.532 | 0.305 | 134.6 |
| attention control | 3.54 | 0.147 | 14.00 | 0.173 | 0.588 | 0.159 | 221.8 |

### Downstream land-cover test (mean IoU)

A U-Net trained on real optical patches from 24 areas outside the test set reaches a mean IoU of **0.543** on the real optical test images, 0.103 on a random real optical image and 0.020 on the SAR input. On the translations it reaches between 0.023 (CUT) and 0.092 (SwinCUT); SWIFT-GAN reaches 0.080. The same network trained directly on SAR reaches 0.484.

### Inference time (256×256 image, batch size 1)

| | SWIFT-GAN | Convolutional generators | SwinCUT, ITTR, UNSB |
| :--- | :---: | :---: | :---: |
| NVIDIA V100 GPU | 16.8 ms | 9.2–15.5 ms | 27.6–49.4 ms |
| Intel Xeon Gold 6252 (8 cores) | 401 ms | 176–191 ms | 928–1,393 ms |

### Standard benchmarks (test splits, last checkpoint)

| Task | FID ↓ | KID ↓ | SSIM (input, output) ↑ |
| :--- | :---: | :---: | :---: |
| Cityscapes Label → Photo | 65.4 | 0.022 | 0.411 |
| Map → Satellite | 64.0 | 0.023 | 0.169 |
| Summer → Winter | 75.9 | 0.005 | 0.892 |
| Horse → Zebra | 131.5 | 0.072 | 0.858 |
| Cat → Dog (AFHQ) | 146.6 | 0.093 | 0.800 |

Phase-locking is suited to translations that keep the layout (Label → Photo, Map → Satellite, season transfer). It is not suited to tasks that must change object shape (Cat → Dog).

---

## Citation

The paper is currently under review at the *International Journal of Digital Earth*. If you use this code, please cite:

```bibtex
@unpublished{komurcu2026swiftgan,
  author = {K{\"o}m{\"u}rc{\"u}, K{\"u}r{\c{s}}at and Paura, Vytautas and Gruzauskas, Valentas and Petkevicius, Linas},
  title  = {Evaluating Unpaired {SAR}-to-Optical Translation against Co-Registered {Sentinel-1/2} Pairs, with a Case Study of Fixed-Phase Amplitude Modulation},
  note   = {Manuscript under review at the International Journal of Digital Earth},
  year   = {2026}
}
```

## License

This project is released under the MIT License (see `LICENSE`).
