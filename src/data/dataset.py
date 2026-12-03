"""PyTorch Dataset and DataLoader builders for the Intel Image Classification task."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from src.data.transforms import (
    DEFAULT_IMAGE_SIZE,
    build_eval_transform,
    build_train_transform,
    load_normalization_stats,
)


@dataclass(frozen=True)
class DataLoaderConfig:
    """Configuration for building train, validation, and test DataLoaders."""

    processed_dir: Path = Path("data/processed")
    project_root: Path = Path(".")
    image_size: tuple[int, int] = DEFAULT_IMAGE_SIZE
    batch_size: int = 32
    eval_batch_size: int | None = None
    num_workers: int = 0
    pin_memory: bool = False


class IntelImageDataset(Dataset):
    """Map-style PyTorch Dataset backed by a processed manifest CSV."""

    def __init__(
        self,
        manifest: Path | pd.DataFrame,
        project_root: Path = Path("."),
        transform: Callable | None = None,
    ) -> None:
        if isinstance(manifest, (str, Path)):
            df = pd.read_csv(manifest)
        else:
            df = manifest.copy()

        if "included" in df.columns:
            df = df[df["included"].astype(bool)].reset_index(drop=True)

        self.df = df.reset_index(drop=True)
        self.project_root = Path(project_root)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor | Image.Image, int]:
        row = self.df.iloc[idx]
        img_path = self.project_root / str(row["image_path"])
        label = int(row["class_index"])

        with Image.open(img_path) as img:
            rgb_image = img.convert("RGB")

        if self.transform is not None:
            image = self.transform(rgb_image)
        else:
            image = rgb_image

        return image, label


def create_dataloaders(
    config: DataLoaderConfig | None = None,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Build train, validation, and test DataLoaders with leakage-free normalization."""
    cfg = config or DataLoaderConfig()
    mean, std = load_normalization_stats(cfg.processed_dir / "normalization_stats.json")

    train_transform = build_train_transform(mean=mean, std=std, image_size=cfg.image_size)
    eval_transform = build_eval_transform(mean=mean, std=std, image_size=cfg.image_size)

    train_dataset = IntelImageDataset(
        manifest=cfg.processed_dir / "train.csv",
        project_root=cfg.project_root,
        transform=train_transform,
    )
    val_dataset = IntelImageDataset(
        manifest=cfg.processed_dir / "val.csv",
        project_root=cfg.project_root,
        transform=eval_transform,
    )
    test_dataset = IntelImageDataset(
        manifest=cfg.processed_dir / "test.csv",
        project_root=cfg.project_root,
        transform=eval_transform,
    )

    eval_bs = cfg.eval_batch_size or cfg.batch_size
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=eval_bs,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=eval_bs,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory,
    )

    return train_loader, val_loader, test_loader
