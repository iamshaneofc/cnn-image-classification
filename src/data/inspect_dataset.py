"""Dataset inspection utility for the Intel Image Classification dataset.

Run once the dataset has been downloaded and extracted into ``data/raw/``:
    python src/data/inspect_dataset.py --data-dir data/raw --report reports/dataset_inspection.md
"""

from __future__ import annotations

import argparse
import hashlib
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, UnidentifiedImageError

EXPECTED_CLASSES = ("buildings", "forest", "glacier", "mountain", "sea", "street")
LABELED_SPLITS = ("seg_train", "seg_test")
ALL_SPLITS = ("seg_train", "seg_test", "seg_pred")
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
EXPECTED_SIZE = (150, 150)
EXPECTED_MODE = "RGB"


@dataclass
class SplitInspection:
    """Aggregated inspection statistics for a single dataset split."""

    name: str
    resolved_dir: Path | None
    exists: bool = False
    total_files: int = 0
    valid_images: int = 0
    class_counts: dict[str, int] = field(default_factory=dict)
    unexpected_classes: list[str] = field(default_factory=list)
    missing_classes: list[str] = field(default_factory=list)
    extension_counts: Counter[str] = field(default_factory=Counter)
    unsupported_files: list[str] = field(default_factory=list)
    corrupted_files: list[tuple[str, str]] = field(default_factory=list)
    dimension_counts: Counter[tuple[int, int]] = field(default_factory=Counter)
    color_mode_counts: Counter[str] = field(default_factory=Counter)
    non_standard_dimensions: list[tuple[str, tuple[int, int]]] = field(default_factory=list)
    non_rgb_files: list[tuple[str, str]] = field(default_factory=list)


def resolve_split_dir(data_dir: Path, split_name: str) -> Path | None:
    """Resolve nested (e.g. seg_train/seg_train) or flat split directories."""
    outer = data_dir / split_name
    if not outer.is_dir():
        return None
    nested = outer / split_name
    if nested.is_dir():
        return nested
    return outer


def discover_dataset_root(data_base: Path = Path("data")) -> Path | None:
    """Locate the dataset root under ``data/`` containing split directories."""
    candidates: list[Path] = [data_base / "raw", data_base / "archive", data_base]
    if data_base.is_dir():
        for child in sorted(p for p in data_base.iterdir() if p.is_dir()):
            if child not in candidates:
                candidates.append(child)

    for candidate in candidates:
        if candidate.is_dir() and any(
            resolve_split_dir(candidate, split) is not None for split in ALL_SPLITS
        ):
            return candidate
    return None


def sha256_file(path: Path, chunk_size: int = 65536) -> str:
    """Compute SHA-256 hex digest of a file using fixed-size chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def inspect_image_file(
    file_path: Path,
    data_dir: Path,
    stats: SplitInspection,
    hash_index: dict[str, list[tuple[str, str]]],
) -> bool:
    """Validate format, readability, dimensions, color mode, and file hash."""
    rel_path = file_path.relative_to(data_dir).as_posix()
    ext = file_path.suffix.lower() or "<no-ext>"
    stats.total_files += 1
    stats.extension_counts[ext] += 1

    if ext not in SUPPORTED_EXTENSIONS:
        stats.unsupported_files.append(rel_path)
        return False

    try:
        with Image.open(file_path) as img:
            img.verify()
        with Image.open(file_path) as img:
            img.load()
            size = img.size
            mode = img.mode
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        stats.corrupted_files.append((rel_path, f"{type(exc).__name__}: {exc}"))
        return False

    stats.valid_images += 1
    stats.dimension_counts[size] += 1
    stats.color_mode_counts[mode] += 1

    if size != EXPECTED_SIZE:
        stats.non_standard_dimensions.append((rel_path, size))
    if mode != EXPECTED_MODE:
        stats.non_rgb_files.append((rel_path, mode))

    file_hash = sha256_file(file_path)
    hash_index[file_hash].append((stats.name, rel_path))
    return True


def inspect_split(
    data_dir: Path,
    split_name: str,
    hash_index: dict[str, list[tuple[str, str]]],
) -> SplitInspection:
    """Inspect a single dataset split (labeled class folders or unlabeled seg_pred)."""
    resolved = resolve_split_dir(data_dir, split_name)
    stats = SplitInspection(name=split_name, resolved_dir=resolved, exists=resolved is not None)
    if resolved is None:
        return stats

    if split_name in LABELED_SPLITS:
        subdirs = sorted(p for p in resolved.iterdir() if p.is_dir())
        found_names = {p.name for p in subdirs}
        stats.missing_classes = [cls for cls in EXPECTED_CLASSES if cls not in found_names]
        stats.unexpected_classes = sorted(found_names - set(EXPECTED_CLASSES))

        for class_dir in subdirs:
            valid_in_class = 0
            for item in sorted(class_dir.rglob("*")):
                if item.is_file() and inspect_image_file(item, data_dir, stats, hash_index):
                    valid_in_class += 1
            stats.class_counts[class_dir.name] = valid_in_class
    else:
        for item in sorted(resolved.rglob("*")):
            if item.is_file():
                inspect_image_file(item, data_dir, stats, hash_index)

    return stats


def summarize_duplicates(
    hash_index: dict[str, list[tuple[str, str]]],
) -> tuple[list[list[tuple[str, str]]], list[list[tuple[str, str]]]]:
    """Separate duplicate file hash groups into within-split and cross-split groups."""
    within_split: list[list[tuple[str, str]]] = []
    cross_split: list[list[tuple[str, str]]] = []

    for occurrences in hash_index.values():
        if len(occurrences) < 2:
            continue
        splits_involved = {split for split, _ in occurrences}
        if len(splits_involved) > 1:
            cross_split.append(occurrences)
        else:
            within_split.append(occurrences)

    return within_split, cross_split


def format_markdown_report(
    data_dir: Path,
    splits: list[SplitInspection],
    within_dups: list[list[tuple[str, str]]],
    cross_dups: list[list[tuple[str, str]]],
) -> str:
    """Build a concise Markdown summary of the dataset inspection."""
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    lines: list[str] = [
        "# Intel Image Classification — Dataset Inspection Report",
        "",
        f"- **Generated:** {timestamp}",
        f"- **Data directory:** `{data_dir.as_posix()}`",
        "",
        "## 1. Split Overview",
        "",
        "| Split | Status | Resolved Path | Total Files | Valid Images | Unsupported | Corrupted |",
        "|---|---|---|---:|---:|---:|---:|",
    ]

    for s in splits:
        status = "Found" if s.exists else "Missing"
        path_str = f"`{s.resolved_dir.as_posix()}`" if s.resolved_dir else "—"
        lines.append(
            f"| `{s.name}` | {status} | {path_str} | {s.total_files} | {s.valid_images} | "
            f"{len(s.unsupported_files)} | {len(s.corrupted_files)} |"
        )

    lines.extend(["", "## 2. Class Counts", ""])
    labeled = [s for s in splits if s.name in LABELED_SPLITS and s.exists]
    if labeled:
        lines.append("| Class | " + " | ".join(f"`{s.name}`" for s in labeled) + " |")
        lines.append("|---|" + "|".join("---:" for _ in labeled) + "|")
        all_classes = list(EXPECTED_CLASSES) + sorted(
            {cls for s in labeled for cls in s.unexpected_classes}
        )
        for cls in all_classes:
            counts = " | ".join(str(s.class_counts.get(cls, 0)) for s in labeled)
            lines.append(f"| `{cls}` | {counts} |")
        for s in labeled:
            if s.missing_classes:
                lines.append(f"- **`{s.name}` missing classes:** {', '.join(s.missing_classes)}")
            if s.unexpected_classes:
                lines.append(f"- **`{s.name}` unexpected classes:** {', '.join(s.unexpected_classes)}")
    else:
        lines.append("No labeled split directories (`seg_train`, `seg_test`) were found.")

    lines.extend(["", "## 3. Formats, Dimensions & Color Modes", ""])
    for s in splits:
        if not s.exists:
            continue
        exts = ", ".join(f"`{k}`: {v}" for k, v in s.extension_counts.most_common()) or "none"
        modes = ", ".join(f"`{k}`: {v}" for k, v in s.color_mode_counts.most_common()) or "none"
        top_dims = ", ".join(
            f"`{w}x{h}`: {c}" for (w, h), c in s.dimension_counts.most_common(5)
        ) or "none"
        lines.append(f"### `{s.name}`")
        lines.append(f"- **Extensions:** {exts}")
        lines.append(f"- **Color modes:** {modes} (non-RGB: {len(s.non_rgb_files)})")
        lines.append(
            f"- **Top dimensions:** {top_dims} "
            f"(non-{EXPECTED_SIZE[0]}x{EXPECTED_SIZE[1]}: {len(s.non_standard_dimensions)})"
        )
        if s.unsupported_files:
            sample = ", ".join(f"`{p}`" for p in s.unsupported_files[:10])
            lines.append(f"- **Unsupported files (first 10):** {sample}")
        if s.corrupted_files:
            sample = ", ".join(f"`{p}` ({err})" for p, err in s.corrupted_files[:10])
            lines.append(f"- **Corrupted/unreadable files (first 10):** {sample}")
        lines.append("")

    lines.extend(["## 4. Exact File-Hash Duplicates (SHA-256)", ""])
    lines.append(f"- **Within-split duplicate groups:** {len(within_dups)}")
    lines.append(f"- **Cross-split duplicate groups (potential leakage):** {len(cross_dups)}")
    if cross_dups:
        lines.append("")
        lines.append("Sample cross-split duplicates (first 10 groups):")
        for group in cross_dups[:10]:
            entries = ", ".join(f"`{rel}`" for _, rel in group)
            lines.append(f"- {entries}")
    if within_dups:
        lines.append("")
        lines.append("Sample within-split duplicates (first 10 groups):")
        for group in within_dups[:10]:
            entries = ", ".join(f"`{rel}`" for _, rel in group)
            lines.append(f"- {entries}")

    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Inspect downloaded Intel Image Classification dataset directories."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Root directory containing seg_train, seg_test, and seg_pred (auto-discovered under data/ if omitted).",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("reports/dataset_inspection.md"),
        help="Output path for the Markdown inspection report.",
    )
    return parser.parse_args()


def main() -> int:
    """Run dataset inspection and save the Markdown report."""
    args = parse_args()
    data_dir: Path | None = args.data_dir

    if data_dir is None:
        data_dir = discover_dataset_root(Path("data"))
        if data_dir is None:
            print(
                f"Error: none of {', '.join(ALL_SPLITS)} could be auto-discovered under data/. "
                "Download and extract the dataset or pass --data-dir explicitly."
            )
            return 1
    elif not data_dir.is_dir():
        print(f"Error: data directory does not exist: {data_dir}")
        return 1

    hash_index: dict[str, list[tuple[str, str]]] = defaultdict(list)
    splits = [inspect_split(data_dir, split_name, hash_index) for split_name in ALL_SPLITS]

    if not any(s.exists for s in splits):
        print(
            f"Error: none of {', '.join(ALL_SPLITS)} found under {data_dir}. "
            "Download and extract the dataset first."
        )
        return 1

    within_dups, cross_dups = summarize_duplicates(hash_index)
    report_text = format_markdown_report(data_dir, splits, within_dups, cross_dups)

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(report_text, encoding="utf-8")

    total_valid = sum(s.valid_images for s in splits)
    total_corrupted = sum(len(s.corrupted_files) for s in splits)
    total_unsupported = sum(len(s.unsupported_files) for s in splits)
    print(f"Inspection complete. Valid images: {total_valid}, Unsupported: {total_unsupported}, Corrupted: {total_corrupted}")
    print(f"Duplicates — within-split groups: {len(within_dups)}, cross-split groups: {len(cross_dups)}")
    print(f"Report saved to: {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
