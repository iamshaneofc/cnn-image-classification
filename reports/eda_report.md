# Phase 2A — Exploratory Data Analysis & Data Quality Report

**Dataset:** Intel Image Classification (`data/archive/`)  
**Sources:** [dataset_inspection.md](dataset_inspection.md), [duplicate_audit.csv](duplicate_audit.csv), [01_eda_and_data_audit.ipynb](../notebooks/01_eda_and_data_audit.ipynb)  
**Scope:** Read-only audit of `seg_train` (`14,034` images) and `seg_test` (`3,000` images). `seg_pred` (`7,301` unlabeled images) is excluded from training and evaluation, and `seg_test` was excluded from all pixel intensity / normalization statistics.

---

## 1. Main Observations

1. **Dataset Scale & Integrity:**
   - Total valid `.jpg` RGB images verified: **24,335** (`14,034` in `seg_train`, `3,000` in `seg_test`, `7,301` in `seg_pred`).
   - Corrupted / unreadable images: **0**. Unsupported formats: **0**. Non-RGB images: **0**.
2. **Class Balance:**
   - All 6 expected categories (`buildings`, `forest`, `glacier`, `mountain`, `sea`, `street`) are well balanced:
     - **`seg_train` (`14,034`):** ranges from `2,191` (`buildings`, `15.61%`) to `2,512` (`mountain`, `17.90%`), `max/min ratio = 1.147`.
     - **`seg_test` (`3,000`):** ranges from `437` (`buildings`, `14.57%`) to `553` (`glacier`, `18.43%`), `max/min ratio = 1.265`.
   - No severe class imbalance requires aggressive resampling or heavy class weighting, though stratified splitting and macro-F1 / per-class metrics remain good practice.
   - Visualization: [class_distribution.png](figures/class_distribution.png), [sample_images_by_class.png](figures/sample_images_by_class.png).
3. **RGB Channel Statistics (`seg_train` Only):**
   - Global normalized pixel mean (`[0, 1]`): **`[0.4302, 0.4575, 0.4538]`** (`R, G, B`).
   - Global normalized pixel std (`[0, 1]`): **`[0.2694, 0.2679, 0.2983]`** (`R, G, B`).
   - Class-level color profiles align with scene semantics: `forest` is darkest and green-dominant (`[0.3284, 0.3561, 0.2425]`), `glacier` is brightest and blue-shifted (`[0.4727, 0.5318, 0.5822]`), `sea` (`[0.4583, 0.4952, 0.5135]`) and `mountain` (`[0.4399, 0.4829, 0.5095]`) lean cool/blue, while `buildings` and `street` are nearly neutral.
   - Visualization: [rgb_channel_distribution.png](figures/rgb_channel_distribution.png).

---

## 2. Data-Quality Issues Identified

1. **Non-Uniform Image Dimensions (`68` total images < 150 px height):**
   - Every labeled image has width `150 px`, but height varies from **`72 px` to `150 px`**:
     - `seg_train`: **48** non-`150x150` images (`buildings`: 1, `forest`: 8, `glacier`: 17, `mountain`: 17, `sea`: 4, `street`: 1).
     - `seg_test`: **7** non-`150x150` images (`forest`: 1, `glacier`: 4, `mountain`: 2).
     - `seg_pred`: **13** non-`150x150` images (from inspection report).
   - Data loaders **cannot** assume `150x150` tensors without explicit resizing.
   - Visualization: [image_dimensions_distribution.png](figures/image_dimensions_distribution.png).
2. **Exact SHA-256 Duplicates & Label Conflicts (`18` labeled groups / `36` files):**
   - **3 train/test leakage groups (`DUP-01` to `DUP-03`):** All 3 pairs also carry conflicting labels across splits (`buildings`/`street`, `mountain`/`glacier`, `street`/`buildings`).
   - **10 conflicting-label within-`seg_train` groups (`DUP-04` to `DUP-06`, `DUP-09` to `DUP-15`):** `3` `buildings` vs. `street`, `6` `glacier` vs. `mountain`, `1` `mountain` vs. `sea` (`20` files). Visual inspection confirms these are genuinely ambiguous scenes (e.g., buildings framing a street, snow-covered mountains, misty ridges).
   - **5 same-class within-`seg_train` duplicate groups (`DUP-07`, `DUP-08`, `DUP-16` to `DUP-18`):** `2` `forest`, `1` `sea`, `2` `street` (`10` files).
   - Note: `seg_pred` also shares `20` exact duplicates with `seg_train`, `4` with `seg_test`, and `5` within `seg_pred` (from `dataset_inspection.md`); since `seg_pred` is excluded from training/evaluation, these do not affect model evaluation.
   - Visualization: [duplicate_and_conflicting_examples.png](figures/duplicate_and_conflicting_examples.png).

---

## 3. Duplicate Handling Recommendations

All duplicate handling should be implemented **non-destructively via manifest files in `data/processed/`** (never deleting or modifying original files under `data/archive/`):

| Duplicate Category | Groups | Files | Recommended Action |
|---|---:|---:|---|
| `seg_train` vs. `seg_test` leakage (`DUP-01`..`DUP-03`) | 3 | 6 | Preserve all `seg_test` images untouched (`keep_in_seg_test_evaluation`); exclude the 3 matching `seg_train` images (`exclude_from_train_leakage`). |
| Within-`seg_train` conflicting labels (`DUP-04`..`DUP-06`, `DUP-09`..`DUP-15`) | 10 | 20 | Flag for manual review (`manual_review_conflicting_labels`); do not auto-assign labels. Unless manually adjudicated, exclude all 20 ambiguous files from the training/validation manifest to avoid contradictory supervision. |
| Within-`seg_train` same-class duplicates (`DUP-07`, `DUP-08`, `DUP-16`..`DUP-18`) | 5 | 10 | Retain one canonical file per group (`keep_canonical_train_copy`, 5 files) and exclude the redundant duplicate (`exclude_redundant_train_copy`, 5 files) from training/validation manifests. |

---

## 4. Proposed Train / Validation / Test Strategy

1. **Test Set Isolation (`seg_test`):**
   - Keep `seg_test` (`3,000` images) completely untouched and unused during preprocessing parameter fitting, hyperparameter tuning, and model selection. Use it once for final evaluation.
2. **Unlabeled Set Exclusion (`seg_pred`):**
   - Exclude `seg_pred` (`7,301` images) from training, validation, normalization fitting, and evaluation.
3. **Training Manifest & Deduplication (Phase 2B):**
   - Build a clean training manifest from `seg_train` excluding the `3` train/test leakage images, the `5` redundant same-class duplicates, and the `20` manually flagged conflicting-label images (yielding **`14,006`** unambiguous deduplicated training images, or `14,016` if the 10 conflicting groups are manually adjudicated prior to Phase 2B).
4. **Stratified Train/Validation Split:**
   - Split the cleaned `seg_train` manifest using a fixed-seed **stratified split** (e.g., `85%` train / `15%` validation, or `80%` / `20%`) so class proportions remain balanced in both folds with zero duplicate overlap between train and validation.
5. **Deterministic Preprocessing:**
   - Apply explicit `Resize((150, 150))` (or target backbone input size) uniformly across train, validation, and test transforms to handle the `68` images with height `< 150 px`.
   - Compute final channel normalization mean/std strictly on the **training fold** (not validation or `seg_test`).
