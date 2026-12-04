"""Test-set evaluation and diagnostic plot generation for IntelSceneCNN."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from torch import nn

from src.data.dataset import DataLoaderConfig, create_dataloaders
from src.data.inspect_dataset import EXPECTED_CLASSES
from src.models import IntelSceneCNN, count_trainable_parameters


def save_confusion_matrix(
    cm: np.ndarray,
    class_names: list[str],
    test_acc: float,
    test_samples: int,
    output_path: Path,
) -> None:
    """Save an annotated confusion matrix heatmap."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 6.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
    )
    ax.set_title(f"Test Confusion Matrix (Accuracy = {test_acc:.4f}, n = {test_samples:,})")
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("True Class")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_prediction_samples(
    records: list[dict[str, object]],
    class_names: list[str],
    title: str,
    output_path: Path,
    project_root: Path = Path("."),
    max_items: int = 12,
) -> None:
    """Save a grid of sample predictions (correct or incorrect) with confidence."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    selected = records[:max_items]
    if not selected:
        return

    cols = 4
    rows = int(np.ceil(len(selected) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(12, 3.2 * rows))
    axes_flat = np.atleast_1d(axes).ravel()

    for ax in axes_flat[len(selected):]:
        ax.axis("off")

    for ax, item in zip(axes_flat, selected):
        img_path = project_root / str(item["image_path"])
        with Image.open(img_path) as img:
            ax.imshow(img.convert("RGB"))
        true_lbl = class_names[int(item["true_idx"])]
        pred_lbl = class_names[int(item["pred_idx"])]
        conf = float(item["confidence"]) * 100.0
        color = "#15803d" if true_lbl == pred_lbl else "#b91c1c"
        ax.set_title(f"T: {true_lbl} | P: {pred_lbl}\nConf: {conf:.1f}%", fontsize=9, color=color)
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(title, fontsize=13, y=0.995)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def evaluate_checkpoint(
    checkpoint_path: Path = Path("models/best_cnn_baseline.pth"),
    processed_dir: Path = Path("data/processed"),
    project_root: Path = Path("."),
    metrics_json: Path = Path("reports/test_evaluation_metrics.json"),
    report_txt: Path = Path("reports/test_classification_report.txt"),
    cm_figure: Path = Path("reports/figures/test_confusion_matrix_5ep.png"),
    correct_figure: Path = Path("reports/figures/sample_correct_predictions.png"),
    incorrect_figure: Path = Path("reports/figures/sample_incorrect_predictions.png"),
    batch_size: int = 64,
) -> dict[str, object]:
    """Evaluate a saved checkpoint once on the untouched test split."""
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    class_names = list(ckpt.get("class_names", EXPECTED_CLASSES))
    dropout = float(ckpt.get("dropout", 0.5))

    model = IntelSceneCNN(num_classes=len(class_names), dropout=dropout).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    loader_cfg = DataLoaderConfig(
        processed_dir=processed_dir,
        project_root=project_root,
        batch_size=batch_size,
        eval_batch_size=batch_size,
        num_workers=0,
        pin_memory=use_cuda,
    )
    _, _, test_loader = create_dataloaders(loader_cfg)
    test_paths = test_loader.dataset.df["image_path"].tolist()

    criterion = nn.CrossEntropyLoss()
    all_preds: list[int] = []
    all_targets: list[int] = []
    all_confs: list[float] = []
    loss_sum = 0.0
    total_samples = 0

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            logits = model(images)
            loss = criterion(logits, labels)
            probs = torch.softmax(logits, dim=1)
            confs, preds = probs.max(dim=1)

            loss_sum += loss.item() * labels.size(0)
            total_samples += labels.size(0)
            all_preds.extend(preds.cpu().tolist())
            all_targets.extend(labels.cpu().tolist())
            all_confs.extend(confs.cpu().tolist())

    test_loss = loss_sum / total_samples
    test_acc = accuracy_score(all_targets, all_preds)
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        all_targets, all_preds, average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        all_targets, all_preds, average="weighted", zero_division=0
    )

    cls_report = classification_report(
        all_targets,
        all_preds,
        target_names=class_names,
        digits=4,
        zero_division=0,
    )
    cm = confusion_matrix(all_targets, all_preds)

    sample_records = [
        {
            "image_path": path,
            "true_idx": t,
            "pred_idx": p,
            "confidence": c,
        }
        for path, t, p, c in zip(test_paths, all_targets, all_preds, all_confs)
    ]
    correct_records = sorted(
        [r for r in sample_records if r["true_idx"] == r["pred_idx"]],
        key=lambda r: float(r["confidence"]),
        reverse=True,
    )
    incorrect_records = sorted(
        [r for r in sample_records if r["true_idx"] != r["pred_idx"]],
        key=lambda r: float(r["confidence"]),
        reverse=True,
    )

    # Spread correct samples across all classes where available
    diverse_correct: list[dict[str, object]] = []
    for cls_idx in range(len(class_names)):
        cls_hits = [r for r in correct_records if r["true_idx"] == cls_idx]
        diverse_correct.extend(cls_hits[:2])

    save_confusion_matrix(cm, class_names, test_acc, total_samples, cm_figure)
    save_prediction_samples(
        diverse_correct or correct_records,
        class_names,
        "Sample Correct Test Predictions (seg_test)",
        correct_figure,
        project_root=project_root,
    )
    save_prediction_samples(
        incorrect_records,
        class_names,
        "Sample Incorrect Test Predictions (Highest Confidence Errors, seg_test)",
        incorrect_figure,
        project_root=project_root,
    )

    payload = {
        "checkpoint_path": checkpoint_path.as_posix(),
        "best_epoch": int(ckpt["epoch"]),
        "checkpoint_val_acc": round(float(ckpt["val_acc"]), 5),
        "checkpoint_val_loss": round(float(ckpt["val_loss"]), 5),
        "trainable_parameters": count_trainable_parameters(model),
        "test_samples": int(total_samples),
        "test_loss": round(float(test_loss), 5),
        "test_accuracy": round(float(test_acc), 5),
        "macro_precision": round(float(macro_p), 5),
        "macro_recall": round(float(macro_r), 5),
        "macro_f1": round(float(macro_f1), 5),
        "weighted_precision": round(float(weighted_p), 5),
        "weighted_recall": round(float(weighted_r), 5),
        "weighted_f1": round(float(weighted_f1), 5),
        "averaging_note": (
            "Macro average weights all 6 classes equally regardless of minor class imbalance; "
            "weighted average weights each class by its seg_test support."
        ),
        "correct_predictions": len(correct_records),
        "incorrect_predictions": len(incorrect_records),
    }

    metrics_json.parent.mkdir(parents=True, exist_ok=True)
    metrics_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    report_txt.parent.mkdir(parents=True, exist_ok=True)
    report_txt.write_text(cls_report, encoding="utf-8")

    print(
        f"Test Evaluation (n={total_samples}) -> "
        f"loss={test_loss:.4f}, acc={test_acc:.4f}, "
        f"macro_P={macro_p:.4f}, macro_R={macro_r:.4f}, macro_F1={macro_f1:.4f}"
    )
    print("\nClassification Report:\n")
    print(cls_report)
    return payload


def main() -> int:
    """CLI entry point for test-set evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate saved IntelSceneCNN checkpoint on seg_test.")
    parser.add_argument("--checkpoint", type=Path, default=Path("models/best_cnn_baseline.pth"))
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    evaluate_checkpoint(checkpoint_path=args.checkpoint, batch_size=args.batch_size)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
