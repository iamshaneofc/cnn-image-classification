# CNN Image Classification — Natural Scene Recognition

## Project Overview

This repository contains the foundation for a Convolutional Neural Network (CNN) multi-class image classification project targeting the **Intel Image Classification** dataset.

**Current Status:** Phase 1 (Project foundation, environment verification, and dataset verification). No models have been implemented, trained, evaluated, or used for prediction yet.

---

## Assignment Objective

Build, evaluate, and document a reproducible PyTorch-based CNN image classification pipeline that accurately classifies natural scene photographs into six predefined categories while maintaining strict separation between training, validation, and test splits.

---

## Dataset Description

- **Dataset Name:** Intel Image Classification (originally published for an Intel image scene classification challenge on Analytics Vidhya DataHack; widely hosted on Kaggle as `puneet6060/intel-image-classification`).
- **Original Source:** Intel / Analytics Vidhya DataHack; Kaggle mirror at `https://www.kaggle.com/datasets/puneet6060/intel-image-classification`.
- **License / Usage Terms:** Listed on Kaggle as **Data files © Original Authors** (originally released by Intel for a public data science challenge). Commonly used for educational, research, and benchmarking purposes with attribution to Intel and Analytics Vidhya; verify terms before any commercial redistribution.
- **Image Format & Dimensions:** `.jpg` RGB color images (3 channels), nominally **150 × 150 pixels** (`(150, 150, 3)`). Actual dimensions across every file should be verified locally during Exploratory Data Analysis (EDA), as downstream pipelines must handle or resize any non-standard dimensions consistently.
- **Storage Requirements (Estimated):** ~340–365 MB compressed archive; ~600–750 MB uncompressed on disk.

### Predefined Splits & Class Counts

The Kaggle archive uses nested split directories (`seg_train/seg_train/`, `seg_test/seg_test/`, and `seg_pred/seg_pred/`):

| Split Directory | Purpose | Verified Image Count |
|---|---|---|
| `seg_train/seg_train/<class>/` | Labeled training set (to be split into train + validation) | 14,034 |
| `seg_test/seg_test/<class>/` | Labeled hold-out test set | 3,000 |
| `seg_pred/seg_pred/` | Unlabeled images for inference | 7,301 |
| **Total** | | **24,335** *(commonly cited as ~25,000)* |

#### Six Classification Categories

| Index | Class Folder | Train (`seg_train`) | Test (`seg_test`) |
|---|---|---|---|
| 0 | `buildings` | 2,191 | 437 |
| 1 | `forest` | 2,271 | 474 |
| 2 | `glacier` | 2,404 | 553 |
| 3 | `mountain` | 2,512 | 525 |
| 4 | `sea` | 2,274 | 510 |
| 5 | `street` | 2,382 | 501 |
| **Total** | **6 classes** | **14,034** | **3,000** |

### Known Limitations & Data Leakage Considerations

- **Visual overlap:** Categories such as `glacier` and `mountain`, or `buildings` and `street`, share strong visual features and are common sources of confusion.
- **Potential duplicates:** Community benchmarks have noted occasional duplicate or near-duplicate images within and across splits. Deduplication checks (e.g., perceptual hashing) should be run during EDA.
- **Strict split isolation:** `seg_test` must remain completely isolated during training, augmentation fitting, normalization statistics calculation, and hyperparameter tuning. Any validation split must be carved exclusively from `seg_train`.
- **Nested directories:** Extracting the Kaggle zip produces nested paths (e.g., `seg_train/seg_train/buildings/`), so data loaders must point to the inner directory level.

---

## Project Structure

```text
cnn-image-classification/
├── app/                # Future inference / demo application (not implemented yet)
├── data/
│   ├── raw/            # Unmodified downloaded dataset (git-ignored)
│   └── processed/      # Cleaned / split artifacts (git-ignored)
├── models/             # Saved model checkpoints and weights (git-ignored)
├── notebooks/          # EDA and experiment notebooks
├── reports/
│   └── figures/        # Generated plots and visual diagnostics
├── src/
│   ├── data/           # Dataset loading, validation, and preprocessing modules
│   ├── models/         # CNN architectures (to be implemented in later phases)
│   └── utils/          # Shared helpers (metrics, seeding, logging)
├── tests/              # Unit and data integrity tests
├── .gitignore
├── README.md
└── requirements.txt
```

---

## Planned Project Workflow

1. **Phase 1 — Foundation & Verification (Current):** Establish repository structure, dependency specification, documentation, and dataset/environment verification.
2. **Phase 2 — Data Ingestion & EDA:** Download and verify the dataset locally (`data/raw/`), audit image shapes/channels/corruptions/duplicates, and create a stratified train/validation split from `seg_train`.
3. **Phase 3 — Baseline CNN & Training Pipeline:** Implement a clean baseline CNN, deterministic training loop, and evaluation metrics.
4. **Phase 4 — Experimentation & Improvement:** Iterate on regularization, data augmentation, learning rate scheduling, and/or transfer learning while tracking validation performance.
5. **Phase 5 — Final Evaluation & Packaging:** Evaluate the selected model once on `seg_test`, document findings in `reports/`, and build a minimal inference entry point in `app/`.

---

## Environment Setup Instructions

Use a dedicated virtual environment so project dependencies remain isolated from global Python installations.

1. **Create and activate a virtual environment (Windows PowerShell):**

   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install --upgrade pip
   ```

   *(Python 3.12 or 3.14 64-bit may be used; ensure your chosen Python version has matching PyTorch CUDA wheels if using a GPU.)*

2. **Install PyTorch & TorchVision (with CUDA support if an NVIDIA GPU is available):**

   ```powershell
   # Example for CUDA 12.6 on Windows (check https://pytorch.org/get-started/locally/ for your driver):
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
   ```

   *(Skip the `--index-url` step only if CPU-only execution is intended.)*

3. **Install remaining project dependencies:**

   ```powershell
   pip install -r requirements.txt
   ```

4. **Verify PyTorch & CUDA availability:**

   ```powershell
   python -c "import torch, torchvision; print(torch.__version__, torchvision.__version__, 'CUDA:', torch.cuda.is_available())"
   ```

---

## Dataset Download Instructions

Raw dataset files are **not** tracked in Git (`data/raw/` is ignored via `.gitignore`).

### Option A: Manual Download via Kaggle Web UI (No CLI setup required)

1. Sign in to Kaggle and open: `https://www.kaggle.com/datasets/puneet6060/intel-image-classification`
2. Click **Download** to obtain `archive.zip` (~340–365 MB).
3. Extract the contents into `data/raw/` so that the inner directories resolve to:
   - `data/raw/seg_train/seg_train/<class>/`
   - `data/raw/seg_test/seg_test/<class>/`
   - `data/raw/seg_pred/seg_pred/`

### Option B: Kaggle CLI (Requires Kaggle Account & API Token)

1. Install the Kaggle CLI inside your activated `.venv`:
   ```powershell
   pip install kaggle
   ```
2. Generate an API token from your Kaggle Account Settings (`Create New Token`) and place `kaggle.json` in `%USERPROFILE%\.kaggle\kaggle.json`.
3. Download and extract into `data/raw/`:
   ```powershell
   kaggle datasets download -d puneet6060/intel-image-classification -p data/raw --unzip
   ```
