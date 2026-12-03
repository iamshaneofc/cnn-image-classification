"""Generate a non-destructive CSV audit of exact SHA-256 duplicates in labeled splits.

Inspects ``seg_train`` and ``seg_test`` without modifying or deleting any image
files, and writes ``reports/duplicate_audit.csv``.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

from src.data.inspect_dataset import (
    LABELED_SPLITS,
    discover_dataset_root,
    resolve_split_dir,
    sha256_file,
)


def recommend_action(
    split_name: str,
    is_cross_split: bool,
    labels_conflict: bool,
    index_in_group: int,
) -> str:
    """Determine non-destructive recommended action for an image in a duplicate group."""
    if is_cross_split:
        if split_name == "seg_test":
            return "keep_in_seg_test_evaluation"
        return "exclude_from_train_leakage"

    if labels_conflict:
        return "manual_review_conflicting_labels"

    if index_in_group == 0:
        return "keep_canonical_train_copy"
    return "exclude_redundant_train_copy"


def build_duplicate_rows(data_dir: Path) -> list[dict[str, str]]:
    """Collect all duplicate groups across seg_train and seg_test as tidy CSV rows."""
    hash_index: dict[str, list[tuple[str, str, str]]] = defaultdict(list)

    for split_name in LABELED_SPLITS:
        resolved = resolve_split_dir(data_dir, split_name)
        if resolved is None:
            raise FileNotFoundError(f"Split directory '{split_name}' not found under {data_dir}")
        for class_dir in sorted(p for p in resolved.iterdir() if p.is_dir()):
            for img_path in sorted(class_dir.rglob("*")):
                if img_path.is_file():
                    rel = img_path.as_posix()
                    digest = sha256_file(img_path)
                    hash_index[digest].append((split_name, class_dir.name, rel))

    duplicate_groups = [
        (digest, entries) for digest, entries in hash_index.items() if len(entries) > 1
    ]
    duplicate_groups.sort(
        key=lambda item: (
            len({split for split, _, _ in item[1]}) == 1,
            item[1][0][2],
        )
    )

    rows: list[dict[str, str]] = []
    for group_idx, (digest, entries) in enumerate(duplicate_groups, start=1):
        group_id = f"DUP-{group_idx:02d}"
        splits = {split for split, _, _ in entries}
        classes = {label for _, label, _ in entries}
        is_cross_split = len(splits) > 1
        labels_conflict = len(classes) > 1
        scope = "seg_train_vs_seg_test" if is_cross_split else f"within_{entries[0][0]}"

        for idx, (split_name, class_label, rel_path) in enumerate(entries):
            rows.append(
                {
                    "duplicate_group_id": group_id,
                    "scope": scope,
                    "image_path": rel_path,
                    "split_name": split_name,
                    "class_label": class_label,
                    "labels_conflict": str(labels_conflict),
                    "recommended_action": recommend_action(
                        split_name=split_name,
                        is_cross_split=is_cross_split,
                        labels_conflict=labels_conflict,
                        index_in_group=idx,
                    ),
                    "sha256": digest,
                }
            )

    return rows


def main() -> int:
    """Run duplicate audit and save CSV report."""
    parser = argparse.ArgumentParser(description="Audit exact duplicate images in seg_train/seg_test.")
    parser.add_argument("--data-dir", type=Path, default=None, help="Dataset root directory.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/duplicate_audit.csv"),
        help="Output CSV path (default: reports/duplicate_audit.csv).",
    )
    args = parser.parse_args()

    data_dir = args.data_dir or discover_dataset_root(Path("data"))
    if data_dir is None or not data_dir.is_dir():
        print("Error: could not locate dataset root under data/.")
        return 1

    rows = build_duplicate_rows(data_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "duplicate_group_id",
        "scope",
        "image_path",
        "split_name",
        "class_label",
        "labels_conflict",
        "recommended_action",
        "sha256",
    ]
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} duplicate audit rows to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
