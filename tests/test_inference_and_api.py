"""Tests for Phase 5 inference pipeline and Phase 6 FastAPI endpoints."""

from __future__ import annotations

import io
import unittest
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient
from PIL import Image

from app.main import app
from src.data.inspect_dataset import EXPECTED_CLASSES
from src.inference.predictor import InvalidImageError, PredictionResult, ScenePredictor

CHECKPOINT_PATH = Path("models/best_cnn_baseline.pth")
TEST_MANIFEST = Path("data/processed/test.csv")


@unittest.skipUnless(CHECKPOINT_PATH.is_file(), "Trained checkpoint models/best_cnn_baseline.pth not found")
class TestInferencePipeline(unittest.TestCase):
    """Verify checkpoint loading, preprocessing, prediction format, and error handling."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.predictor = ScenePredictor(checkpoint_path=CHECKPOINT_PATH)
        cls.sample_image_path = Path(pd.read_csv(TEST_MANIFEST).iloc[0]["image_path"])

    def test_checkpoint_loads_six_classes(self) -> None:
        self.assertEqual(self.predictor.class_names, list(EXPECTED_CLASSES))

    def test_predict_from_file_path_returns_valid_result(self) -> None:
        result = self.predictor.predict(self.sample_image_path)
        self.assertIsInstance(result, PredictionResult)
        self.assertIn(result.predicted_class, EXPECTED_CLASSES)
        self.assertEqual(result.predicted_class, EXPECTED_CLASSES[result.predicted_class_index])
        self.assertEqual(set(result.probabilities.keys()), set(EXPECTED_CLASSES))
        self.assertAlmostEqual(sum(result.probabilities.values()), 1.0, places=4)
        self.assertAlmostEqual(result.confidence, result.probabilities[result.predicted_class], places=5)

    def test_predict_handles_non_standard_grayscale_image(self) -> None:
        gray = Image.new("L", (90, 120), color=128)
        buf = io.BytesIO()
        gray.save(buf, format="PNG")
        result = self.predictor.predict(buf.getvalue())
        self.assertIn(result.predicted_class, EXPECTED_CLASSES)
        self.assertAlmostEqual(sum(result.probabilities.values()), 1.0, places=4)

    def test_invalid_inputs_raise_invalid_image_error(self) -> None:
        with self.assertRaises(InvalidImageError):
            self.predictor.predict(Path("does_not_exist_12345.jpg"))
        with self.assertRaises(InvalidImageError):
            self.predictor.predict(b"")
        with self.assertRaises(InvalidImageError):
            self.predictor.predict(b"not a valid image payload")


@unittest.skipUnless(CHECKPOINT_PATH.is_file(), "Trained checkpoint models/best_cnn_baseline.pth not found")
class TestFastAPIApp(unittest.TestCase):
    """Verify /health, /classes, /predict, and invalid upload handling."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.sample_image_path = Path(pd.read_csv(TEST_MANIFEST).iloc[0]["image_path"])

    def test_health_and_classes_endpoints(self) -> None:
        with TestClient(app) as client:
            health_resp = client.get("/health")
            self.assertEqual(health_resp.status_code, 200)
            health_data = health_resp.json()
            self.assertEqual(health_data["status"], "ok")
            self.assertTrue(health_data["model_loaded"])

            classes_resp = client.get("/classes")
            self.assertEqual(classes_resp.status_code, 200)
            classes_data = classes_resp.json()
            self.assertEqual(classes_data["classes"], list(EXPECTED_CLASSES))
            self.assertEqual(classes_data["class_to_index"]["buildings"], 0)
            self.assertEqual(classes_data["class_to_index"]["street"], 5)

    def test_predict_endpoint_valid_image(self) -> None:
        image_bytes = self.sample_image_path.read_bytes()
        with TestClient(app) as client:
            resp = client.post(
                "/predict",
                files={"file": ("sample.jpg", image_bytes, "image/jpeg")},
            )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertIn(data["predicted_class"], EXPECTED_CLASSES)
        self.assertIn(data["predicted_class_index"], range(6))
        self.assertEqual(set(data["probabilities"].keys()), set(EXPECTED_CLASSES))
        self.assertAlmostEqual(sum(data["probabilities"].values()), 1.0, places=4)
        self.assertAlmostEqual(data["confidence"], data["probabilities"][data["predicted_class"]], places=5)

    def test_predict_endpoint_rejects_invalid_and_unsupported_uploads(self) -> None:
        with TestClient(app) as client:
            corrupt_resp = client.post(
                "/predict",
                files={"file": ("broken.jpg", b"corrupt-jpeg-bytes", "image/jpeg")},
            )
            self.assertEqual(corrupt_resp.status_code, 400)

            empty_resp = client.post(
                "/predict",
                files={"file": ("empty.jpg", b"", "image/jpeg")},
            )
            self.assertEqual(empty_resp.status_code, 400)

            text_resp = client.post(
                "/predict",
                files={"file": ("notes.txt", b"hello world", "text/plain")},
            )
            self.assertEqual(text_resp.status_code, 400)


if __name__ == "__main__":
    unittest.main(verbosity=2)
