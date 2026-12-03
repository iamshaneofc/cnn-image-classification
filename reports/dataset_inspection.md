# Intel Image Classification — Dataset Inspection Report

- **Generated:** 2026-12-03 01:37:47 UTC
- **Data directory:** `data/archive`

## 1. Split Overview

| Split | Status | Resolved Path | Total Files | Valid Images | Unsupported | Corrupted |
|---|---|---|---:|---:|---:|---:|
| `seg_train` | Found | `data/archive/seg_train/seg_train` | 14034 | 14034 | 0 | 0 |
| `seg_test` | Found | `data/archive/seg_test/seg_test` | 3000 | 3000 | 0 | 0 |
| `seg_pred` | Found | `data/archive/seg_pred/seg_pred` | 7301 | 7301 | 0 | 0 |

## 2. Class Counts

| Class | `seg_train` | `seg_test` |
|---|---:|---:|
| `buildings` | 2191 | 437 |
| `forest` | 2271 | 474 |
| `glacier` | 2404 | 553 |
| `mountain` | 2512 | 525 |
| `sea` | 2274 | 510 |
| `street` | 2382 | 501 |

## 3. Formats, Dimensions & Color Modes

### `seg_train`
- **Extensions:** `.jpg`: 14034
- **Color modes:** `RGB`: 14034 (non-RGB: 0)
- **Top dimensions:** `150x150`: 13986, `150x113`: 7, `150x135`: 3, `150x111`: 3, `150x108`: 2 (non-150x150: 48)

### `seg_test`
- **Extensions:** `.jpg`: 3000
- **Color modes:** `RGB`: 3000 (non-RGB: 0)
- **Top dimensions:** `150x150`: 2993, `150x141`: 1, `150x110`: 1, `150x76`: 1, `150x149`: 1 (non-150x150: 7)

### `seg_pred`
- **Extensions:** `.jpg`: 7301
- **Color modes:** `RGB`: 7301 (non-RGB: 0)
- **Top dimensions:** `150x150`: 7288, `150x133`: 1, `150x139`: 1, `150x108`: 1, `150x124`: 1 (non-150x150: 13)

## 4. Exact File-Hash Duplicates (SHA-256)

- **Within-split duplicate groups:** 20
- **Cross-split duplicate groups (potential leakage):** 27

Sample cross-split duplicates (first 10 groups):
- `seg_train/seg_train/buildings/17425.jpg`, `seg_pred/seg_pred/23916.jpg`
- `seg_train/seg_train/buildings/3869.jpg`, `seg_pred/seg_pred/9130.jpg`
- `seg_train/seg_train/buildings/4000.jpg`, `seg_pred/seg_pred/17644.jpg`
- `seg_train/seg_train/buildings/4634.jpg`, `seg_test/seg_test/street/21170.jpg`
- `seg_train/seg_train/forest/10721.jpg`, `seg_pred/seg_pred/10873.jpg`
- `seg_train/seg_train/forest/17378.jpg`, `seg_pred/seg_pred/10225.jpg`
- `seg_train/seg_train/mountain/10214.jpg`, `seg_pred/seg_pred/13465.jpg`
- `seg_train/seg_train/mountain/14341.jpg`, `seg_test/seg_test/glacier/21469.jpg`
- `seg_train/seg_train/mountain/15355.jpg`, `seg_pred/seg_pred/291.jpg`
- `seg_train/seg_train/mountain/3439.jpg`, `seg_pred/seg_pred/6300.jpg`

Sample within-split duplicates (first 10 groups):
- `seg_train/seg_train/buildings/4551.jpg`, `seg_train/seg_train/street/1495.jpg`
- `seg_train/seg_train/buildings/5069.jpg`, `seg_train/seg_train/street/2764.jpg`
- `seg_train/seg_train/buildings/9769.jpg`, `seg_train/seg_train/street/7293.jpg`
- `seg_train/seg_train/forest/15657.jpg`, `seg_train/seg_train/forest/18807.jpg`
- `seg_train/seg_train/forest/8688.jpg`, `seg_train/seg_train/forest/8689.jpg`
- `seg_train/seg_train/glacier/10234.jpg`, `seg_train/seg_train/mountain/7654.jpg`
- `seg_train/seg_train/glacier/16044.jpg`, `seg_train/seg_train/mountain/17775.jpg`
- `seg_train/seg_train/glacier/16827.jpg`, `seg_train/seg_train/mountain/15770.jpg`
- `seg_train/seg_train/glacier/19319.jpg`, `seg_train/seg_train/mountain/6518.jpg`
- `seg_train/seg_train/glacier/8191.jpg`, `seg_train/seg_train/mountain/16696.jpg`
