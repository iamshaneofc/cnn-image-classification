"""Baseline training script for IntelSceneCNN.

Trains on the leakage-free 80/20 training/validation splits produced by
``src/data/prepare_splits.py`` without touching ``seg_test``.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn

from src.data.dataset import DataLoaderConfig, create_dataloaders
from src.data.inspect_dataset import EXPECTED_CLASSES
from src.data.transforms import load_normalization_stats
from src.models import IntelSceneCNN, count_trainable_parameters


@dataclass(frozen=True)
class TrainConfig:
    """Reproducible hyperparameters and paths for baseline CNN training."""

    processed_dir: Path = Path("data/processed")
    project_root: Path = Path(".")
    checkpoint_path: Path = Path("models/best_cnn_baseline.pth")
    history_csv: Path = Path("reports/training_history.csv")
    config_json: Path = Path("reports/training_config.json")
    curves_figure: Path = Path("reports/figures/training_curves_5ep.png")
    epochs: int = 5
    batch_size: int = 64
    eval_batch_size: int = 64
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    dropout: float = 0.5
    num_workers: int = 0
    seed: int = 42


def set_seed(seed: int) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, float]:
    """Run one training or validation epoch and return (average_loss, accuracy)."""
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    grad_ctx = torch.enable_grad() if is_train else torch.no_grad()
    with grad_ctx:
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            logits = model(images)
            loss = criterion(logits, labels)

            if is_train:
                loss.backward()
                optimizer.step()

            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            total_correct += (logits.argmax(dim=1) == labels).sum().item()
            total_samples += batch_size

    return total_loss / total_samples, total_correct / total_samples


def save_training_curves(history_df: pd.DataFrame, output_path: Path) -> None:
    """Plot training vs. validation loss and accuracy curves."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(history_df["epoch"], history_df["train_loss"], marker="o", label="Train Loss")
    axes[0].plot(history_df["epoch"], history_df["val_loss"], marker="s", label="Val Loss")
    axes[0].set_title("Training vs. Validation Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].set_xticks(history_df["epoch"])
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(history_df["epoch"], history_df["train_acc"], marker="o", label="Train Accuracy")
    axes[1].plot(history_df["epoch"], history_df["val_acc"], marker="s", label="Val Accuracy")
    axes[1].set_title("Training vs. Validation Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_xticks(history_df["epoch"])
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def train_baseline(cfg: TrainConfig | None = None) -> dict[str, object]:
    """Train IntelSceneCNN for configured epochs, saving best validation checkpoint."""
    config = cfg or TrainConfig()
    set_seed(config.seed)

    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")

    loader_cfg = DataLoaderConfig(
        processed_dir=config.processed_dir,
        project_root=config.project_root,
        batch_size=config.batch_size,
        eval_batch_size=config.eval_batch_size,
        num_workers=config.num_workers,
        pin_memory=use_cuda,
    )
    train_loader, val_loader, _ = create_dataloaders(loader_cfg)
    mean, std = load_normalization_stats(config.processed_dir / "normalization_stats.json")

    model = IntelSceneCNN(num_classes=len(EXPECTED_CLASSES), dropout=config.dropout).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    config.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    history: list[dict[str, object]] = []
    best_val_acc = -1.0
    best_val_loss = float("inf")
    best_epoch = -1

    print(
        f"Starting training on {device} "
        f"({torch.cuda.get_device_name(0) if use_cuda else 'CPU'}) | "
        f"params={count_trainable_parameters(model):,} | epochs={config.epochs}"
    )

    for epoch in range(1, config.epochs + 1):
        t0 = time.perf_counter()
        train_loss, train_acc = run_epoch(model, train_loader, criterion, device, optimizer=optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, device, optimizer=None)
        elapsed = time.perf_counter() - t0

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 5),
                "train_acc": round(train_acc, 5),
                "val_loss": round(val_loss, 5),
                "val_acc": round(val_acc, 5),
                "epoch_time_sec": round(elapsed, 2),
            }
        )

        saved_note = ""
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_val_loss = val_loss
            best_epoch = epoch
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_acc": float(val_acc),
                    "val_loss": float(val_loss),
                    "class_names": list(EXPECTED_CLASSES),
                    "normalization_stats": {"mean": mean, "std": std},
                    "dropout": config.dropout,
                    "seed": config.seed,
                },
                config.checkpoint_path,
            )
            saved_note = " [saved best]"

        print(
            f"Epoch {epoch}/{config.epochs} ({elapsed:.1f}s) | "
            f"train_loss={train_loss:.4f}, train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f}, val_acc={val_acc:.4f}{saved_note}"
        )

    history_df = pd.DataFrame(history)
    config.history_csv.parent.mkdir(parents=True, exist_ok=True)
    history_df.to_csv(config.history_csv, index=False)
    save_training_curves(history_df, config.curves_figure)

    summary = {
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if use_cuda else None,
        "torch_version": torch.__version__,
        "trainable_parameters": count_trainable_parameters(model),
        "optimizer": "Adam",
        "loss_function": "CrossEntropyLoss",
        "epochs": config.epochs,
        "batch_size": config.batch_size,
        "learning_rate": config.learning_rate,
        "weight_decay": config.weight_decay,
        "dropout": config.dropout,
        "seed": config.seed,
        "train_samples": len(train_loader.dataset),
        "val_samples": len(val_loader.dataset),
        "best_epoch": best_epoch,
        "best_val_acc": round(float(best_val_acc), 5),
        "best_val_loss": round(float(best_val_loss), 5),
        "checkpoint_path": config.checkpoint_path.as_posix(),
        "history_csv": config.history_csv.as_posix(),
        "curves_figure": config.curves_figure.as_posix(),
        "config": {k: (v.as_posix() if isinstance(v, Path) else v) for k, v in asdict(config).items()},
    }
    config.config_json.parent.mkdir(parents=True, exist_ok=True)
    config.config_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    """CLI entry point for baseline CNN training."""
    parser = argparse.ArgumentParser(description="Train IntelSceneCNN baseline.")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = TrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        eval_batch_size=args.batch_size,
        learning_rate=args.lr,
        seed=args.seed,
    )
    summary = train_baseline(cfg)
    print(f"Training complete. Best val_acc={summary['best_val_acc']} at epoch {summary['best_epoch']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
