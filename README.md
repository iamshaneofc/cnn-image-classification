# CNN Image Classification — Natural Scene Recognition

## Project Objective

Build, audit, train, evaluate, and serve a reproducible PyTorch Convolutional Neural Network (CNN) pipeline for 6-class natural scene classification on the **Intel Image Classification** dataset while preventing data leakage and maintaining strict separation between training, validation, and final test evaluation.

**Classes (6):** `0: buildings`, `1: forest`, `2: glacier`, `3: mountain`, `4: sea`, `5: street`

---

## Dataset Description & Data Auditing

- **Dataset:** Intel Image Classification (originally published for Analytics Vidhya DataHack; hosted on Kaggle as `puneet6060/intel-image-classification`).
- **Original Split Counts (`data/archive/`):**
  - `seg_train`: `14,034` `.jpg` RGB images
  - `seg_test`: `3,000` `.jpg` RGB images (kept completely isolated until final evaluation)
  - `seg_pred`: `7,301` unlabeled `.jpg` images (excluded from training, validation, normalization fitting, and evaluation)
  - Total audited: `24,335` valid `.jpg` RGB images (`0` corrupted, `0` unsupported formats, `0` non-RGB)
- **Data Quality & Leakage Audit (`src/data/inspect_dataset.py`, `src/data/duplicate_audit.py`):**
  - **Non-uniform heights:** `68` images (`48` in `seg_train`, `7` in `seg_test`, `13` in `seg_pred`) have `width = 150 px` and `height < 150 px` (`72–149 px`). All images are explicitly resized to `150 × 150`.
  - **SHA-256 duplicate audit (`reports/duplicate_audit.csv`, `18` labeled groups):**
    - `3` `seg_train` ↔ `seg_test` leakage groups (excluded from `seg_train`, preserved in `seg_test`).
    - `10` within-`seg_train` conflicting-label groups (`20` files flagged for manual review and excluded from training).
    - `5` within-`seg_train` same-class duplicate groups (`5` canonical copies retained, `5` redundant copies excluded).
- **Cleaned Manifests & Split (`src/data/prepare_splits.py`, `data/processed/`):**
  - Cleaned training pool: **`14,006`** images (`14,034 - 28` excluded).
  - Stratified 80/20 split (`random_state=42`): **`11,204`** training images (`train.csv`) and **`2,802`** validation images (`val.csv`), with **`0`** SHA-256 hash overlap across `train`, `val`, and `test`.
  - Untouched hold-out test manifest: **`3,000`** images (`test.csv`).
- **Preprocessing & Normalization (`src/data/transforms.py`):**
  - Channel statistics computed strictly on the `11,204` training-fold images (`data/processed/normalization_stats.json`):
    - `mean = [0.430386, 0.457343, 0.4532]`
    - `std = [0.26934, 0.268094, 0.298733]`
  - Training transform: `Resize((150, 150))` → `RandomHorizontalFlip(p=0.5)` → `RandomRotation(10°)` → `ColorJitter(0.1, 0.1, 0.1)` → `ToTensor()` → `Normalize(mean, std)`.
  - Validation, test, and inference transform: `Resize((150, 150))` → `ToTensor()` → `Normalize(mean, std)` (deterministic, no augmentation).

---

## CNN Architecture (`src/models/cnn.py`)

`IntelSceneCNN` is a custom lightweight CNN (`1,439,270` trainable parameters, verified via `count_trainable_parameters`) mapping `[B, 3, 150, 150]` RGB batches to `[B, 6]` raw logits:

- **Feature Extractor (`self.features`):** 4 blocks of `Conv2d(3×3, padding=1, bias=False)` → `BatchNorm2d` → `ReLU` → `MaxPool2d(2, 2)` with channels **`3 → 32 → 64 → 128 → 256`**, followed by `AdaptiveAvgPool2d((4, 4))`.
- **Classifier Head (`self.classifier`):** `Flatten` (`4,096` features) → `Linear(4096, 256)` → `ReLU` → `Dropout(p=0.5)` → `Linear(256, 6)`.

### Layer Roles Explained
- **`Conv2d`:** Learns local spatial filters (edges, textures, shapes) across RGB channels while preserving spatial dimensions via `padding=1`.
- **`BatchNorm2d`:** Normalizes feature map activations per channel across each mini-batch, stabilizing gradients and accelerating convergence.
- **`ReLU`:** Applies non-linear activation (`max(0, x)`) so stacked convolutions can represent complex visual hierarchies without vanishing positive gradients.
- **`MaxPool2d`:** Downsamples spatial resolution by `2×` per block, increasing receptive field size and providing local translation invariance while reducing VRAM usage.
- **`AdaptiveAvgPool2d((4, 4))`:** Pools each of the `256` feature maps to a fixed `4 × 4` spatial grid regardless of minor upstream spatial rounding, keeping the dense head compact (`4,096` features).
- **`Flatten`:** Reshapes the `[B, 256, 4, 4]` feature tensor into a `[B, 4096]` vector for fully connected layers.
- **`Dropout(p=0.5)`:** Randomly zeroes 50% of hidden units during training to prevent co-adaptation and reduce overfitting.

---

## Training Configuration & Baseline Results (5 Epochs)

Baseline training was executed locally on an **NVIDIA GeForce GTX 1650 Ti (4 GB VRAM)** with `torch 2.10.0+cu126` (`reports/training_config.json`):

- **Optimizer:** `Adam` (`lr=0.001`, `weight_decay=0.0001`)
- **Loss Function:** `CrossEntropyLoss`
- **Batch Size:** `64` | **Epochs:** `5` | **Seed:** `42`
- **Saved Checkpoint:** `models/best_cnn_baseline.pth` (selected by highest validation accuracy, git-ignored)

### Epoch-by-Epoch Training & Validation History (`reports/training_history.csv`)

| Epoch | Train Loss | Train Acc | Val Loss | Val Acc | Time (s) | Checkpoint |
|---:|---:|---:|---:|---:|---:|---|
| 1 | 1.0125 | 0.6209 | 0.9187 | 0.6863 | 112.9 | Saved best |
| 2 | 0.7215 | 0.7371 | 1.1306 | 0.6231 | 91.1 | — |
| 3 | 0.6675 | 0.7607 | 0.6492 | 0.7805 | 44.2 | Saved best |
| 4 | 0.6086 | 0.7883 | 0.5478 | 0.8012 | 53.1 | Saved best |
| **5** | **0.5697** | **0.8021** | **0.5309** | **0.8119** | **51.1** | **Saved best** |

> **Training Observation:** Validation accuracy improved from `0.6863` to **`0.8119`** (`val_loss=0.5309`) with no overfitting (`val_acc > train_acc` due to training-time dropout and augmentation). Because both training and validation losses were still steadily decreasing at Epoch 5, the 5-epoch baseline shows mild underfitting and leaves headroom for longer training schedules (e.g., 15–20 epochs with learning-rate scheduling).

---

## Final Test Set Evaluation (`seg_test`, `n = 3,000`)

Evaluated once on the untouched `seg_test` split using the Epoch 5 checkpoint (`reports/test_evaluation_metrics.json`, `reports/test_classification_report.txt`):

| Metric | Value |
|---|---:|
| **Test Accuracy** | **0.8090 (80.90%)** |
| **Test Loss** | **0.5166** |
| **Macro Precision / Recall / F1** | **0.8151 / 0.8088 / 0.8079** |
| **Weighted Precision / Recall / F1** | **0.8128 / 0.8090 / 0.8070** |
| Correct / Incorrect Predictions | `2,427` / `573` |

*Averaging note:* **Macro averaging** weights all 6 classes equally (best for checking balanced per-class competence), while **weighted averaging** weights each class by its `seg_test` sample count (`support`).

### Per-Class Classification Report

| Class | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| `buildings` | 0.8815 | 0.6979 | 0.7791 | 437 |
| `forest` | 0.8404 | 0.9662 | 0.8989 | 474 |
| `glacier` | 0.7823 | 0.7993 | 0.7907 | 553 |
| `mountain` | 0.8326 | 0.7105 | 0.7667 | 525 |
| `sea` | 0.7492 | 0.8725 | 0.8062 | 510 |
| `street` | 0.8048 | 0.8064 | 0.8056 | 501 |

### Evaluation Plots (`reports/figures/`)
- Training vs. Validation Loss & Accuracy: [`reports/figures/training_curves_5ep.png`](reports/figures/training_curves_5ep.png)
- Test Confusion Matrix: [`reports/figures/test_confusion_matrix_5ep.png`](reports/figures/test_confusion_matrix_5ep.png)
- Sample Correct Predictions: [`reports/figures/sample_correct_predictions.png`](reports/figures/sample_correct_predictions.png)
- Sample Incorrect Predictions: [`reports/figures/sample_incorrect_predictions.png`](reports/figures/sample_incorrect_predictions.png)

---

## Project Structure

```text
cnn-image-classification/
├── app/
│   ├── __init__.py
│   └── main.py                               # FastAPI inference service (/health, /classes, /predict)
├── data/
│   ├── archive/                              # Extracted Kaggle dataset (git-ignored)
│   ├── archive.zip                           # Downloaded Kaggle archive (git-ignored)
│   ├── processed/                            # Generated CSV manifests & normalization_stats.json (git-ignored)
│   └── raw/                                  # Placeholder directory
├── models/                                   # Saved checkpoint best_cnn_baseline.pth (git-ignored)
├── notebooks/
│   ├── 01_eda_and_data_audit.ipynb           # Executed EDA & duplicate audit notebook
│   └── 02_cnn_training_colab.ipynb           # Prepared Colab GPU training & evaluation notebook
├── reports/
│   ├── figures/                              # EDA, training curves, confusion matrix, sample predictions
│   ├── dataset_inspection.md
│   ├── duplicate_audit.csv
│   ├── eda_report.md
│   ├── test_classification_report.txt
│   ├── test_evaluation_metrics.json
│   ├── training_config.json
│   └── training_history.csv
├── src/
│   ├── data/
│   │   ├── dataset.py                        # IntelImageDataset & create_dataloaders
│   │   ├── duplicate_audit.py                # SHA-256 duplicate auditor
│   │   ├── inspect_dataset.py                # Dataset integrity & dimension checker
│   │   ├── prepare_splits.py                 # Manifests, 80/20 stratified split & train RGB stats
│   │   └── transforms.py                     # Train (augmented) & eval transforms
│   ├── inference/
│   │   ├── __init__.py
│   │   └── predictor.py                      # ScenePredictor & CLI entry point
│   ├── models/
│   │   ├── __init__.py
│   │   └── cnn.py                            # IntelSceneCNN & count_trainable_parameters
│   └── training/
│       ├── __init__.py
│       ├── evaluate.py                       # seg_test evaluator & diagnostic plot generator
│       └── train.py                          # Reproducible training & validation loop
├── tests/
│   ├── test_data_pipeline.py
│   ├── test_inference_and_api.py
│   └── test_model.py
├── .gitignore
├── README.md
└── requirements.txt
```

---

## Reproducing Setup, Training, Inference & API

### 1. Environment Setup (Python 3.12)
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

### 2. Data Audit, Training & Evaluation
Place the extracted Intel Image Classification dataset (`puneet6060/intel-image-classification`) under `data/archive/`:

```powershell
python src/data/inspect_dataset.py
python -m src.data.duplicate_audit
python -m src.data.prepare_splits
python -m src.training.train --epochs 5 --batch-size 64 --lr 0.001 --seed 42
python -m src.training.evaluate --checkpoint models/best_cnn_baseline.pth --batch-size 64
```

*(Alternatively, [`notebooks/02_cnn_training_colab.ipynb`](notebooks/02_cnn_training_colab.ipynb) provides an equivalent prepared workflow for Google Colab T4 GPU with Google Drive backup.)*

### 3. Single-Image Inference (CLI)
```powershell
python -m src.inference.predictor --image data/archive/seg_test/seg_test/buildings/20057.jpg
```

### 4. FastAPI Inference Service
Start the API server (loads `models/best_cnn_baseline.pth` once at startup via FastAPI `lifespan`):
```powershell
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

**Endpoints:**
- `GET /health` — Service health, model loaded status, device, and checkpoint path.
- `GET /classes` — List of 6 class names and `class_to_index` mapping.
- `POST /predict` — Multipart image upload returning predicted class, index, confidence, and all class probabilities.

**Example Request:**
```bash
curl -X POST "http://127.0.0.1:8000/predict" -F "file=@data/archive/seg_test/seg_test/buildings/20057.jpg"
```

**Example Response:**
```json
{
  "predicted_class": "buildings",
  "predicted_class_index": 0,
  "confidence": 0.651658,
  "probabilities": {
    "buildings": 0.651658,
    "forest": 0.025766,
    "glacier": 0.027709,
    "mountain": 0.068983,
    "sea": 0.109032,
    "street": 0.116852
  }
}
```

### 5. Running Tests
```powershell
python -m unittest discover -s tests -v
```
