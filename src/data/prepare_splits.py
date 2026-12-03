"""Build cleaned dataset manifests, stratified train/val splits, and train RGB stats.

This module uses only non-PyTorch dependencies (pandas, numpy, Pillow,
scikit-learn) and leaves all original dataset files untouched.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

from src.data.inspect_dataset import (
    EXPECTED_CLASSES,
    discover_dataset_root,
    resolve_split_dir,
    sha256_file,
)

CLASS_TO_IDX = {name: idx for idx, name in enumerate(EXPECTED_CLASSES)}
MANIFEST_COLUMNS = [
    "image_path",
    "class_name",
    "class_index",
    "split",
    "included",
    "exclusion_reason",
]
IMAGE_SIZE = (150, 150)


def load_exclusion_map(duplicate_csv: Path) -> dict[str, str]:
    """Map seg_train relative image paths to exclusion reasons from duplicate audit."""
    if not duplicate_csv.is_file():
        raise FileNotFoundError(f"Duplicate audit CSV not found: {duplicate_csv}")

    audit_df = pd.read_csv(duplicate_csv)
    train_dups = audit_df[audit_df["split_name"] == "seg_train"]

    exclusions: dict[str, str] = {}
    for _, row in train_dups.iterrows():
        action = str(row["recommended_action"])
        if action in {
            "exclude_from_train_leakage",
            "manual_review_conflicting_labels",
            "exclude_redundant_train_copy",
        }:
            exclusions[str(row["image_path"])] = action
    return exclusions


def build_cleaned_train_manifest(
    data_dir: Path,
    duplicate_csv: Path,
    project_root: Path = Path("."),
) -> pd.DataFrame:
    """Create the non-destructive manifest for seg_train applying duplicate rules."""
    train_dir = resolve_split_dir(data_dir, "seg_train")
    if train_dir is None:
        raise FileNotFoundError(f"seg_train directory not found under {data_dir}")

    exclusions = load_exclusion_map(duplicate_csv)
    rows: list[dict[str, object]] = []

    for class_name in EXPECTED_CLASSES:
        class_dir = train_dir / class_name
        if not class_dir.is_dir():
            raise FileNotFoundError(f"Expected class directory missing: {class_dir}")
        class_idx = CLASS_TO_IDX[class_name]

        for img_path in sorted(class_dir.rglob("*.jpg")):
            rel_path = img_path.relative_to(project_root).as_posix()
            reason = exclusions.get(rel_path, "")
            rows.append(
                {
                    "image_path": rel_path,
                    "class_name": class_name,
                    "class_index": class_idx,
                    "split": "seg_train",
                    "included": reason == "",
                    "exclusion_reason": reason,
                }
            )

    return pd.DataFrame(rows, columns=MANIFEST_COLUMNS)


def build_test_manifest(
    data_dir: Path,
    project_root: Path = Path("."),
) -> pd.DataFrame:
    """Create the manifest for the untouched seg_test evaluation split."""
    test_dir = resolve_split_dir(data_dir, "seg_test")
    if test_dir is None:
        raise FileNotFoundError(f"seg_test directory not found under {data_dir}")

    rows: list[dict[str, object]] = []
    for class_name in EXPECTED_CLASSES:
        class_dir = test_dir / class_name
        if not class_dir.is_dir():
            raise FileNotFoundError(f"Expected class directory missing: {class_dir}")
        class_idx = CLASS_TO_IDX[class_name]

        for img_path in sorted(class_dir.rglob("*.jpg")):
            rel_path = img_path.relative_to(project_root).as_posix()
            rows.append(
                {
                    "image_path": rel_path,
                    "class_name": class_name,
                    "class_index": class_idx,
                    "split": "test",
                    "included": True,
                    "exclusion_reason": "",
                }
            )

    return pd.DataFrame(rows, columns=MANIFEST_COLUMNS)


def create_stratified_split(
    cleaned_manifest: pd.DataFrame,
    val_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Perform a reproducible stratified train/validation split from included rows."""
    included_df = cleaned_manifest[cleaned_manifest["included"]].copy().reset_index(drop=True)
    train_idx, val_idx = train_test_split(
        included_df.index,
        test_size=val_size,
        random_state=random_state,
        stratify=included_df["class_index"],
    )

    train_df = included_df.loc[sorted(train_idx)].copy().reset_index(drop=True)
    val_df = included_df.loc[sorted(val_idx)].copy().reset_index(drop=True)
    train_df["split"] = "train"
    val_df["split"] = "val"
    return train_df, val_df


def verify_no_hash_overlap(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    project_root: Path = Path("."),
) -> dict[str, int]:
    """Verify zero SHA-256 file-hash duplicates across train, val, and test."""
    train_hashes = {sha256_file(project_root / p) for p in train_df["image_path"]}
    val_hashes = {sha256_file(project_root / p) for p in val_df["image_path"]}
    test_hashes = {sha256_file(project_root / p) for p in test_df["image_path"]}

    train_val_overlap = len(train_hashes & val_hashes)
    train_test_overlap = len(train_hashes & test_hashes)
    val_test_overlap = len(val_hashes & test_hashes)

    if train_val_overlap or train_test_overlap or val_test_overlap:
        raise ValueError(
            "Duplicate hash overlap detected: "
            f"train-val={train_val_overlap}, train-test={train_test_overlap}, val-test={val_test_overlap}"
        )

    return {
        "train_unique_hashes": len(train_hashes),
        "val_unique_hashes": len(val_hashes),
        "test_unique_hashes": len(test_hashes),
        "train_val_overlap": train_val_overlap,
        "train_test_overlap": train_test_overlap,
        "val_test_overlap": val_test_overlap,
    }


def compute_rgb_normalization_stats(
    train_df: pd.DataFrame,
    project_root: Path = Path("."),
    image_size: tuple[int, int] = IMAGE_SIZE,
) -> dict[str, object]:
    """Compute per-channel RGB mean and std strictly from the training fold."""
    channel_sum = np.zeros(3, dtype=np.float64)
    channel_sq_sum = np.zeros(3, dtype=np.float64)
    pixel_count = 0

    for rel_path in train_df["image_path"]:
        with Image.open(project_root / rel_path) as img:
            resized = img.convert("RGB").resize(image_size, Image.Resampling.BILINEAR)
            arr = np.asarray(resized, dtype=np.float32) / 255.0
        h, w, _ = arr.shape
        pixel_count += h * w
        channel_sum += arr.sum(axis=(0, 1))
        channel_sq_sum += (arr ** 2).sum(axis=(0, 1))

    mean = (channel_sum / pixel_count).tolist()
    std = np.sqrt(channel_sq_sum / pixel_count - np.square(mean)).tolist()

    return {
        "mean": [round(float(x), 6) for x in mean],
        "std": [round(float(x), 6) for x in std],
        "image_size": list(image_size),
        "num_train_images": int(len(train_df)),
        "computed_on": "train_fold_only",
    }


def main() -> int:
    """Generate cleaned manifest, stratified splits, hash checks, and train RGB stats."""
    parser = argparse.ArgumentParser(description="Prepare cleaned manifests and 80/20 splits.")
    parser.add_argument("--data-dir", type=Path, default=None, help="Dataset root directory.")
    parser.add_argument(
        "--duplicate-csv",
        type=Path,
        default=Path("reports/duplicate_audit.csv"),
        help="Path to duplicate_audit.csv.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/processed"),
        help="Output directory for processed manifests and stats.",
    )
    parser.add_argument("--val-size", type=float, default=0.2, help="Validation fraction (default: 0.2).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    args = parser.parse_args()

    data_dir = args.data_dir or discover_dataset_root(Path("data"))
    if data_dir is None or not data_dir.is_dir():
        print("Error: dataset root could not be located under data/.")
        return 1

    cleaned_manifest = build_cleaned_train_manifest(data_dir, args.duplicate_csv)
    test_manifest = build_test_manifest(data_dir)
    train_df, val_df = create_stratified_split(
        cleaned_manifest, val_size=args.val_size, random_state=args.seed
    )
    hash_report = verify_no_hash_overlap(train_df, val_df, test_manifest)
    norm_stats = compute_rgb_normalization_stats(train_df)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    cleaned_manifest.to_csv(args.output_dir / "cleaned_manifest.csv", index=False)
    train_df.to_csv(args.output_dir / "train.csv", index=False)
    val_df.to_csv(args.output_dir / "val.csv", index=False)
    test_manifest.to_csv(args.output_dir / "test.csv", index=False)
    (args.output_dir / "normalization_stats.json").write_text(
        json.dumps(norm_stats, indent=2) + "\n", encoding="utf-8"
    )

    total_raw = len(cleaned_manifest)
    included_count = int(cleaned_manifest["included"].sum())
    excluded_count = total_raw - included_count
    print(f"Cleaned seg_train manifest: total={total_raw}, included={included_count}, excluded={excluded_count}")
    print(f"Exclusions by reason: {cleaned_manifest.loc[~cleaned_manifest['included'], 'exclusion_reason'].value_counts().to_dict()}")
    print(f"Split sizes -> train: {len(train_df)}, val: {len(val_df)}, test: {len(test_manifest)}")
    print(f"Hash overlap check: {hash_report}")
    print(f"Train RGB normalization stats: {norm_stats}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
