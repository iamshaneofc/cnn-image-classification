# CNN Image Classification — Natural Scene Recognition

## Project Overview

This repository implements a reproducible PyTorch Convolutional Neural Network (CNN) pipeline for 6-class natural scene classification on the **Intel Image Classification** dataset.

**Classes (6):** `0: buildings`, `1: forest`, `2: glacier`, `3: mountain`, `4: sea`, `5: street`

**Objective:** Build a leakage-free preprocessing, dataset, and custom CNN pipeline while keeping `seg_test` strictly isolated for final evaluation and excluding unlabeled `seg_pred` images from training and evaluation.

> **Important Notice:** No model has been trained yet. No trained checkpoint, accuracy, loss, precision, recall, F1 score, or confusion matrix results are available yet.

---

## Completed Work

1. **Dataset Inspection & Exploratory Data Analysis (EDA):**
   - Audited all `24,335` `.jpg` images across `data/archive/` (`reports/dataset_inspection.md`, `notebooks/01_eda_and_data_audit.ipynb`, `reports/eda_report.md`, and 5 diagnostic plots in `reports/figures/`).
   - Verified `100%` `.jpg` `RGB` images with `0` corrupted or unsupported files.
   - Identified `68` images shorter than `150 px` in height (`48` in `seg_train`, `7` in `seg_test`, `13` in `seg_pred`; width `150 px`, height `72–150 px`), requiring explicit resizing.
   - Inspected class balance (`max/min` ratio `1.147` in `seg_train`, `1.265` in `seg_test`) and computed per-channel RGB intensity distributions strictly on `seg_train`.
2. **SHA-256 Duplicate & Leakage Audit:**
   - Audited exact file-hash duplicates in `seg_train` and `seg_test` (`reports/duplicate_audit.csv`, `18` labeled groups / `36` rows):
     - `3` cross-split `seg_train` ↔ `seg_test` duplicate groups (all with conflicting labels).
     - `10` within-`seg_train` duplicate groups with conflicting labels (`20` files).
     - `5` within-`seg_train` same-class duplicate groups (`10` files).
3. **Cleaned Manifests, Stratified Split & Normalization Statistics:**
   - Built non-destructive manifests under `data/processed/` (`src/data/prepare_splits.py`) without altering original files.
   - Excluded `28` `seg_train` images (`3` train/test leakage + `20` conflicting-label manual-review flags + `5` redundant same-class copies).
   - Created a reproducible 80/20 stratified train/validation split (`random_state=42`), kept `seg_test` separate, and verified `0` SHA-256 hash overlaps across splits.
   - Computed RGB channel normalization statistics strictly on the training fold (`data/processed/normalization_stats.json`: `mean=[0.430386, 0.457343, 0.4532]`, `std=[0.26934, 0.268094, 0.298733]`).
4. **Custom CNN Architecture Implemented:**
   - Implemented `IntelSceneCNN` in `src/models/cnn.py` (no pretrained weights or transfer learning).

### Verified Dataset & Split Counts

| Split / Pool | Count | Notes |
|---|---:|---|
| Original `seg_train` | 14,034 | Labeled training pool before deduplication |
| Original `seg_test` | 3,000 | Untouched hold-out evaluation split |
| Unlabeled `seg_pred` | 7,301 | Excluded from training, validation, and evaluation |
| **Cleaned training pool** | **14,006** | `14,034 - 28` excluded duplicate/conflicting images |
| **Train split (`train.csv`)** | **11,204** | 80% stratified split (`seed=42`) |
| **Validation split (`val.csv`)** | **2,802** | 20% stratified split (`seed=42`) |
| **Test split (`test.csv`)** | **3,000** | Separate untouched `seg_test` manifest |

#### Per-Class Split Distribution

| Class (`class_index`) | `train.csv` | `val.csv` | `test.csv` |
|---|---:|---:|---:|
| `buildings` (`0`) | 1,750 | 437 | 437 |
| `forest` (`1`) | 1,815 | 454 | 474 |
| `glacier` (`2`) | 1,918 | 480 | 553 |
| `mountain` (`3`) | 2,003 | 501 | 525 |
| `sea` (`4`) | 1,817 | 455 | 510 |
| `street` (`5`) | 1,901 | 475 | 501 |
| **Total** | **11,204** | **2,802** | **3,000** |

---

## CNN Architecture (`src/models/cnn.py`)

`IntelSceneCNN` is a lightweight custom CNN designed for `150 × 150` RGB inputs (`[B, 3, 150, 150]`) returning raw logits `[B, 6]`:

- **Feature Extractor (`self.features`):**
  - 4 convolutional blocks (`Conv2d(3×3, padding=1, bias=False)` → `BatchNorm2d` → `ReLU` → `MaxPool2d(2, 2)`)
  - Channel progression: **`3 → 32 → 64 → 128 → 256`**
  - Spatial pooling finish: **`AdaptiveAvgPool2d((4, 4))`** (`[B, 256, 4, 4]`)
- **Classification Head (`self.classifier`):**
  - `Flatten` (`4,096` features) → `Linear(4096, 256)` → `ReLU` → `Dropout(p=0.5)` → `Linear(256, 6)`
- **Output:** `[B, 6]` raw unnormalized logits for the six classes.
- **Parameter Count:** **`1,439,270` trainable parameters** *(analytical estimate calculated from layer dimensions; not yet runtime-verified locally because `torch` is not installed in `.venv`)*.

---

## Current Implementation Status

| Stage / Component | Status | Evidence |
|---|---|---|
| Dataset inspection (`inspect_dataset.py`) | **Implemented & executed** | `reports/dataset_inspection.md` |
| EDA notebook (`01_eda_and_data_audit.ipynb`) | **Implemented & executed** | `reports/eda_report.md`, `reports/figures/*.png` |
| Duplicate audit (`duplicate_audit.py`) | **Implemented & executed** | `reports/duplicate_audit.csv` |
| Manifest & 80/20 split generation (`prepare_splits.py`) | **Implemented & executed** | `data/processed/*.csv` |
| Training-fold normalization stats | **Implemented & executed** | `data/processed/normalization_stats.json` |
| PyTorch transforms & data augmentation (`transforms.py`) | **Implemented, not runtime-verified** | AST-checked; PyTorch tests skipped locally |
| `IntelImageDataset` & DataLoaders (`dataset.py`) | **Implemented, not runtime-verified** | AST-checked; PyTorch tests skipped locally |
| `IntelSceneCNN` (`src/models/cnn.py`) | **Implemented, not runtime-verified** | Static checks pass; PyTorch tests skipped locally |
| PyTorch runtime tests (`tests/test_data_pipeline.py`, `tests/test_model.py`) | **Implemented, skipped locally** | `8` static/manifest tests pass; `5` PyTorch tests skipped (`torch` absent in `.venv`) |
| Google Colab training notebook (`02_cnn_training_colab.ipynb`) | **Prepared, NOT executed** | Valid `nbformat` v4 (`11` unexecuted code cells) |
| Training/validation loop execution & checkpoint saving | **Prepared in Colab notebook, NOT executed** | `models/` contains only `.gitkeep` |
| Test-set evaluation, classification metrics, confusion matrix | **Prepared in Colab notebook, NOT executed** | No trained model or evaluation results exist yet |
| Prediction / inference pipeline (`app/`) | **Not implemented** | `app/` contains only `.gitkeep` |

---

## Project Structure

```text
cnn-image-classification/
├── app/                                      # Placeholder for future inference app (not implemented)
├── data/
│   ├── archive/                              # Extracted Kaggle dataset (git-ignored)
│   ├── archive.zip                           # Downloaded Kaggle archive (git-ignored)
│   ├── processed/                            # Generated manifests & normalization_stats.json (git-ignored)
│   └── raw/                                  # Placeholder directory (git-ignored contents)
├── models/                                   # Saved checkpoints target directory (git-ignored; empty)
├── notebooks/
│   ├── 01_eda_and_data_audit.ipynb           # Executed EDA & duplicate audit notebook
│   └── 02_cnn_training_colab.ipynb           # Prepared, unexecuted Colab GPU training notebook
├── reports/
│   ├── figures/                              # 5 EDA PNG visualizations
│   ├── dataset_inspection.md                 # Automated file/dimension/hash inspection summary
│   ├── duplicate_audit.csv                   # 18-group (36-row) labeled duplicate audit log
│   └── eda_report.md                         # Consolidated EDA & split strategy report
├── src/
│   ├── data/
│   │   ├── dataset.py                        # IntelImageDataset & create_dataloaders
│   │   ├── duplicate_audit.py                # SHA-256 duplicate auditor for seg_train/seg_test
│   │   ├── inspect_dataset.py                # Dataset discovery & integrity checker
│   │   ├── prepare_splits.py                 # Cleaned manifests, 80/20 split & train RGB stats
│   │   └── transforms.py                     # PyTorch train (augmented) & eval transforms
│   ├── models/
│   │   ├── __init__.py
│   │   └── cnn.py                            # IntelSceneCNN & count_trainable_parameters
│   └── utils/                                # Placeholder utility package
├── tests/
│   ├── test_data_pipeline.py                 # Manifest, split, overlap, & PyTorch DataLoader tests
│   └── test_model.py                         # Static & PyTorch CNN runtime tests
├── .gitignore
├── README.md
└── requirements.txt
```

---

## Environment and Setup

### 1. Python Environment & Dependencies
- **Python requirement:** Python **3.12** (`3.12.4` used in the project-local `.venv`).
- Create and activate `.venv` (Windows PowerShell):
  ```powershell
  py -3.12 -m venv .venv
  .\.venv\Scripts\Activate.ps1
  python -m pip install --upgrade pip
  ```
- Install CUDA-enabled PyTorch and TorchVision first if running locally with an NVIDIA GPU (example for CUDA 12.6):
  ```powershell
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
  ```
- Install project dependencies from `requirements.txt` (`torch>=2.8.0`, `torchvision>=0.23.0`, `numpy>=2.0.0`, `pandas>=2.2.2`, `matplotlib>=3.9.0`, `seaborn>=0.13.2`, `Pillow>=11.0.0`, `scikit-learn>=1.6.0`, `jupyter>=1.1.1`):
  ```powershell
  pip install -r requirements.txt
  ```
  *(Note: In the current local `.venv`, non-PyTorch packages are installed and verified, while `torch` and `torchvision` are not installed locally because downloading the ~2.6 GB CUDA wheel stalled on the local network.)*

### 2. Dataset Placement
Download the Intel Image Classification archive (`puneet6060/intel-image-classification` on Kaggle) to `data/archive.zip` and extract into `data/archive/` so the split directories resolve to:
- `data/archive/seg_train/seg_train/<class>/`
- `data/archive/seg_test/seg_test/<class>/`
- `data/archive/seg_pred/seg_pred/`

*(Both `data/archive/` and `data/archive.zip` are excluded by `.gitignore`.)*

### 3. Data Pipeline & Test Commands
Run from the repository root with `.venv` active:

```powershell
# 1. Inspect extracted dataset integrity, dimensions, and SHA-256 duplicates
python src/data/inspect_dataset.py

# 2. Generate duplicate audit CSV (reports/duplicate_audit.csv)
python -m src.data.duplicate_audit

# 3. Generate cleaned manifests, 80/20 stratified split, and train-fold RGB stats
python -m src.data.prepare_splits

# 4. Run test suite
python -m unittest discover -s tests -v
```

> **Local Test Note:** Without `torch` and `torchvision` installed in `.venv`, **8** static/manifest tests pass and **5** PyTorch runtime tests (`TestPyTorchPipeline` and `TestIntelSceneCNNRuntime`) are skipped. PyTorch runtime tests do **not** run or pass locally until PyTorch is installed.

---

## Colab Workflow (`notebooks/02_cnn_training_colab.ipynb`)

`notebooks/02_cnn_training_colab.ipynb` is a **prepared, unexecuted notebook** designed to run Phase 4 training and evaluation on a Google Colab T4 GPU using the repository's existing `IntelSceneCNN`, `IntelImageDataset`, `train.csv`, `val.csv`, `test.csv`, and `normalization_stats.json`.

### Expected Google Drive Layout (`MyDrive/cnn-image-classification/`)
Upload these local files before opening the notebook in Colab:
- `archive.zip` (from `data/archive.zip`)
- `processed/train.csv`
- `processed/val.csv`
- `processed/test.csv`
- `processed/normalization_stats.json`

When executed in Colab (with **Runtime → Change runtime type → T4 GPU**), the notebook is configured to clone this repository, extract `archive.zip` to Colab local storage, run the full `unittest` suite, train for 5 baseline epochs, evaluate on `test.csv`, and save checkpoints and reports to `MyDrive/cnn-image-classification/outputs/baseline_5ep/`. None of those training or evaluation steps have been executed yet.
