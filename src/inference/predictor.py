"""Reusable inference pipeline for trained IntelSceneCNN checkpoints."""

from __future__ import annotations

import argparse
import io
import json
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import torch
from PIL import Image, UnidentifiedImageError

from src.data.inspect_dataset import EXPECTED_CLASSES
from src.data.transforms import (
    DEFAULT_IMAGE_SIZE,
    build_eval_transform,
    load_normalization_stats,
)
from src.models import IntelSceneCNN


class InvalidImageError(ValueError):
    """Raised when an input image is empty, unreadable, corrupted, or unsupported."""


@dataclass(frozen=True)
class PredictionResult:
    """Structured prediction output for a single input image."""

    predicted_class: str
    predicted_class_index: int
    confidence: float
    probabilities: dict[str, float]


def _load_rgb_image(source: str | Path | bytes | BinaryIO | Image.Image) -> Image.Image:
    """Decode and validate an image from a path, raw bytes, stream, or PIL Image."""
    if isinstance(source, Image.Image):
        return source.convert("RGB")

    try:
        if isinstance(source, (str, Path)):
            path = Path(source)
            if not path.is_file():
                raise InvalidImageError(f"Image file not found: {path}")
            with Image.open(path) as img:
                img.load()
                return img.convert("RGB")

        if isinstance(source, (bytes, bytearray)):
            if not source:
                raise InvalidImageError("Uploaded image payload is empty.")
            with Image.open(io.BytesIO(source)) as img:
                img.load()
                return img.convert("RGB")

        if hasattr(source, "read"):
            raw = source.read()
            if not raw:
                raise InvalidImageError("Uploaded image stream is empty.")
            with Image.open(io.BytesIO(raw)) as img:
                img.load()
                return img.convert("RGB")
    except InvalidImageError:
        raise
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise InvalidImageError(f"Invalid or corrupted image: {exc}") from exc

    raise InvalidImageError(f"Unsupported image input type: {type(source).__name__}")


class ScenePredictor:
    """Loads a saved IntelSceneCNN checkpoint and runs deterministic inference."""

    def __init__(
        self,
        checkpoint_path: Path = Path("models/best_cnn_baseline.pth"),
        stats_fallback_path: Path = Path("data/processed/normalization_stats.json"),
        device: str | torch.device | None = None,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(f"Model checkpoint not found: {self.checkpoint_path}")

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        ckpt = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)
        self.class_names: list[str] = list(ckpt.get("class_names", EXPECTED_CLASSES))
        dropout = float(ckpt.get("dropout", 0.5))

        norm_stats = ckpt.get("normalization_stats")
        if norm_stats and "mean" in norm_stats and "std" in norm_stats:
            mean = list(norm_stats["mean"])
            std = list(norm_stats["std"])
        else:
            mean, std = load_normalization_stats(stats_fallback_path)

        self.transform = build_eval_transform(mean=mean, std=std, image_size=DEFAULT_IMAGE_SIZE)

        self.model = IntelSceneCNN(num_classes=len(self.class_names), dropout=dropout).to(self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()

    @torch.inference_mode()
    def predict(self, source: str | Path | bytes | BinaryIO | Image.Image) -> PredictionResult:
        """Predict scene class, probabilities, and confidence for one image."""
        rgb_image = _load_rgb_image(source)
        tensor = self.transform(rgb_image).unsqueeze(0).to(self.device)
        logits = self.model(tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu().tolist()

        pred_idx = int(max(range(len(probs)), key=lambda i: probs[i]))
        prob_map = {
            name: round(float(prob), 6) for name, prob in zip(self.class_names, probs)
        }
        return PredictionResult(
            predicted_class=self.class_names[pred_idx],
            predicted_class_index=pred_idx,
            confidence=round(float(probs[pred_idx]), 6),
            probabilities=prob_map,
        )


def main() -> int:
    """CLI entry point for single-image inference."""
    parser = argparse.ArgumentParser(description="Run IntelSceneCNN inference on a single image.")
    parser.add_argument("--image", type=Path, required=True, help="Path to input image.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("models/best_cnn_baseline.pth"),
        help="Path to trained checkpoint.",
    )
    args = parser.parse_args()

    predictor = ScenePredictor(checkpoint_path=args.checkpoint)
    result = predictor.predict(args.image)
    print(
        json.dumps(
            {
                "predicted_class": result.predicted_class,
                "predicted_class_index": result.predicted_class_index,
                "confidence": result.confidence,
                "probabilities": result.probabilities,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
