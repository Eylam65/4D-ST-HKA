# Chest-Oriented 4D-ST-HKA

**Four-Dimensional Spatio-Temporal Hierarchical Keypoint Aggregation for Single-Person Martial Arts Action Recognition**

**Authors:** Tandri Wibowo¹, Setiawan Joddy¹, and Devi Fitrianah²  
¹ *Computer Science Department, School of Computer Science, Binus University, Jakarta, Indonesia*  
² *Computer Science Department, BINUS Graduate Program - Master of Computer Science, Binus University, Jakarta, Indonesia*

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Eylam65/4D-ST-HKA/blob/main/notebooks/Train_4D_ST_HKA_Real_Dataset.ipynb)
[![Interactive Studio](https://img.shields.io/badge/Interactive_Demo-GitHub_Pages-1E3A8A)](https://eylam65.github.io/4D-ST-HKA/)
[![License: MIT](https://img.shields.io/badge/License-MIT-047857.svg)](LICENSE)

---

## Overview

Monocular two-dimensional (2D) skeleton action recognition methods such as 2D ST-HKA drop depth along the camera optical axis (losing $\cos^2\theta$ of true 3D strike displacement) and collapse person-instance pooling when only one practitioner appears ($I = 1$). **Chest-Oriented 4D-ST-HKA** is a single-camera 4D (3D space plus time) skeleton recognition framework designed for uninstrumented solo martial arts video:

- **Chest-Oriented 360-deg Biomechanical Engine (27 channels):** Pelvis-centered 3D lifting with an orthonormal chest frame $(\mathbf{e}_{\text{lat}}, \mathbf{e}_{\text{up}}, \mathbf{n}_{\text{chest}})$, continuous $360^\circ$ chest azimuth $\psi_{\text{chest}}$, 3-cue Front/Back score $s_{\text{front}}$, 12 interior joint angles, and soft 1-DoF knee-hinge and anterior strike depth-flip rectification.
- **Residual LayerScale & Calibrated `VG-MaxPool` ($V=33 \rightarrow P=5$):** Isolates noisy monocular $Z$-jitter from planar $(X, Y)$ signals and pools landmarks into five anatomical kinematic chains (`Axial/Head`, `L/R Arms`, `L/R Legs`), cutting synthetic occlusion pooling MSE by `99.57%` (`0.27319 -> 0.00117` across 2,000 trials).
- **Hybrid MS-TCN + Temporal Transformer & 5-Stream Simplex Fusion:** Combines multi-scale dilated temporal convolutions ($k \in \{3, 5, 9\}$) with a 2-layer pre-norm Temporal Transformer across five kinematic views (3D Position, Chest-4D, Chest-Angle, 3D Bone, 4D Motion) fused with validation-only simplex weights.

![4D-ST-HKA Architecture](docs/figures/fig4_updated_4d_st_hka_architecture.png)

---

## Verified Benchmark Results (`N = 759`, 5-Fold `StratifiedGroupKFold`)

All models are trained and evaluated on the identical leakage-free 5-fold `StratifiedGroupKFold` (`seed = 0`, internal `15%` validation split, 4-view TTA) curated from `1,404` raw UCF101 and Kinetics-400/700 clips down to `N = 759` quality-controlled solo clips across five unarmed disciplines (`PunchingBag: 195`, `SpeedBag: 98`, `TaiChi: 140`, `Kicking: 230`, `Capoeira: 96`).

| Method | Streams | Correct / 759 | Pooled Acc (%) | 95% Wilson CI (%) | Macro-F1 (%) | Params | GPU (ms/clip) | Paired McNemar vs. Proposed |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Image-2D (`B_img2D_flat`) | 1 | 561 / 759 | 73.91 | `[70.67, 76.91]` | 73.64 | 471,686 | 2.63 | `p = 2.43e-6` (`92` vs. `38`) |
| 3D ST-GCN | 1 | 579 / 759 | 76.28 | `[73.13, 79.17]` | 77.16 | 1,300,046 | 3.30 | `p = 0.00362` (`91` vs. `55`) |
| 2D ST-HKA (`A0`) | 1 | 588 / 759 | 77.47 | `[74.36, 80.30]` | 77.98 | 471,686 | 2.72 | `p = 0.0108` (`66` vs. `39`) |
| 3D SKP | 1 | 591 / 759 | 77.87 | `[74.78, 80.67]` | 77.90 | **379,174** | **1.91** | `p = 0.0549` (`84` vs. `60`) |
| 3D HD-GCN | 1 | 599 / 759 | 78.92 | `[75.88, 81.67]` | 79.42 | 1,268,322 | 13.14 | `p = 0.178` (`70` vs. `54`) |
| `A4` *(1-Stream Core Ablation)* | 1 | 609 / 759 | 80.24 | `[77.25, 82.91]` | 79.79 | 571,294 | 15.22 | `p = 0.556` (`39` vs. `33`) |
| **`4D-ST-HKA` (Proposed)** | **5** | **615 / 759** | **81.03** | **`[78.08, 83.66]`** | **81.20** | 2,830,476 | 64.56 | **Reference** |

> **Runtime Note:** GPU forward latency (`1.91–64.56 ms/clip` on NVIDIA T4) is reported separately from offline CPU pose extraction via MediaPipe BlazePose `full` (`5.76 s/clip` median, `5.96 s/clip` mean). Single-stream ablation `A4` (`80.24%`, `571.3K` params) differs from full 5-stream `4D-ST-HKA` (`81.03%`) on only `33` vs. `39` clips (`p = 0.556`), confirming that the chest-oriented biomechanical core drives the primary gain.

---

## Repository Layout

```text
4D-ST-HKA/
├── notebooks/
│   └── Train_4D_ST_HKA_Real_Dataset.ipynb   # End-to-end Google Colab T4 GPU notebook
├── src/
│   ├── fourd_sthka.py                       # Canonical PyTorch library (models, biomechanics, stats)
│   ├── build_notebook.py                    # Rebuilds the Colab notebook from fourd_sthka.py
│   └── smoke_test.py                        # Local CPU biomechanical & model verification suite
├── scripts/
│   └── download_kinetics_local.py           # Downloads Kinetics clips from public YouTube IDs
├── data/
│   ├── kinetics_martial_arts_annotations.csv
│   └── kinetics_martial_arts_v2_annotations.csv
├── results/
│   ├── qc.json                              # Full 1,404 -> 759 single-person QC manifest
│   ├── results_5cls.json                    # Primary 5-class 5-fold CV predictions & metrics
│   ├── results_6cls.json                    # Archived 6-class split (HighKick vs. SideKick)
│   └── eq_verified_numbers.json             # Deterministic Wilson/McNemar/Fisher & occlusion audit
├── paper/
│   └── verified_references.bib              # 49 DOI-verified IEEEtran references
└── docs/
    ├── index.html                           # Standalone Interactive HTML5 Paper Explorer Studio
    └── figures/                             # 300-DPI manuscript figures (Figs. 1–9)
```

---

## Quickstart & Reproduction

### 1. Local CPU Biomechanical & Architecture Verification (~15 seconds)
```bash
pip install -r requirements.txt
python src/smoke_test.py
```
Verifies 360-deg front/back orientation (`0 deg` / `+-180 deg`), 180-deg and 90-deg joint angles, soft 1-DoF backward-knee rectification, exact left/right mirror-flip equivariance, and an end-to-end 3-fold smoke run across all architectures.

### 2. Full Google Colab Reproduction (T4 GPU)
1. Click the **Open In Colab** badge above (or upload `notebooks/Train_4D_ST_HKA_Real_Dataset.ipynb` to Google Colab with a T4 GPU runtime).
2. Mount Google Drive (`DRIVE_ROOT = "/content/drive/MyDrive/4D_ST_HKA"`).
3. **Dataset Notice (Copyright Compliance):** Raw `.mp4` videos from UCF101 and YouTube/Kinetics-400/700 are not redistributed in this repository. Instead, this repository provides:
   - `results/qc.json`: exact clip filenames and automated MediaPipe BlazePose (`full`) kept/dropped audit for all `1,404 -> 759` clips.
   - `data/kinetics_martial_arts_v2_annotations.csv` and `scripts/download_kinetics_local.py`: scripts to fetch the public Kinetics clips locally via `yt-dlp`.
   - Automatic UCF101 download (`BoxingPunchingBag`, `BoxingSpeedBag`, `TaiChi`) inside the Colab notebook.

### 3. Interactive HTML5 Explorer
Open `docs/index.html` locally in any browser (zero backend required), or enable **GitHub Pages** (`Settings -> Pages -> Source: main /docs`) to view it live at `https://eylam65.github.io/4D-ST-HKA/`.

---

## Citation

If you use this codebase, QC manifest, or benchmark protocol, please cite:

```bibtex
@inproceedings{wibowo2026fourdsthka,
  author    = {Tandri Wibowo and Setiawan Joddy and Devi Fitrianah},
  title     = {Four-Dimensional Spatio-Temporal Hierarchical Keypoint Aggregation for Single-Person Martial Arts Action Recognition},
  year      = {2026},
  note      = {Computer Science Department, Binus University, Jakarta, Indonesia}
}
```

## License

Released under the [MIT License](LICENSE). Third-party benchmark datasets (UCF101, Kinetics-400/700) and MediaPipe BlazePose remain governed by their respective licenses.
