"""PyTorch image preprocessing and augmentation transforms.

Training transforms apply mild data augmentation (horizontal flip, small rotation,
and mild color jitter), while validation and test transforms remain deterministic.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

from torchvision import transforms

DEFAULT_IMAGE_SIZE: tuple[int, int] = (150, 150)


def load_normalization_stats(
    stats_path: Path = Path("data/processed/normalization_stats.json"),
) -> tuple[list[float], list[float]]:
    """Load RGB channel mean and std computed strictly on the training fold."""
    if not stats_path.is_file():
        raise FileNotFoundError(
            f"Normalization stats not found at {stats_path}. Run src/data/prepare_splits.py first."
        )
    payload = json.loads(stats_path.read_text(encoding="utf-8"))
    return list(payload["mean"]), list(payload["std"])


def build_train_transform(
    mean: Sequence[float],
    std: Sequence[float],
    image_size: tuple[int, int] = DEFAULT_IMAGE_SIZE,
) -> transforms.Compose:
    """Create training preprocessing pipeline with mild data augmentation."""
    return transforms.Compose(
        [
            transforms.Resize(image_size),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=list(mean), std=list(std)),
        ]
    )


def build_eval_transform(
    mean: Sequence[float],
    std: Sequence[float],
    image_size: tuple[int, int] = DEFAULT_IMAGE_SIZE,
) -> transforms.Compose:
    """Create deterministic preprocessing pipeline for validation and test splits."""
    return transforms.Compose(
        [
            transforms.Resize(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=list(mean), std=list(std)),
        ]
    )
