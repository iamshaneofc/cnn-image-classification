"""Verification tests for Phase 2B manifests, splits, and preprocessing pipeline."""

from __future__ import annotations

import ast
import importlib.util
import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src.data.inspect_dataset import EXPECTED_CLASSES, sha256_file
from src.data.prepare_splits import CLASS_TO_IDX, IMAGE_SIZE, MANIFEST_COLUMNS

TORCH_AVAILABLE = (
    importlib.util.find_spec("torch") is not None
    and importlib.util.find_spec("torchvision") is not None
)

PROCESSED_DIR = Path("data/processed")


class TestDataManifestsAndPreprocessing(unittest.TestCase):
    """Non-PyTorch verification tests that run without torch/torchvision."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.cleaned_df = pd.read_csv(PROCESSED_DIR / "cleaned_manifest.csv")
        cls.train_df = pd.read_csv(PROCESSED_DIR / "train.csv")
        cls.val_df = pd.read_csv(PROCESSED_DIR / "val.csv")
        cls.test_df = pd.read_csv(PROCESSED_DIR / "test.csv")
        cls.norm_stats = json.loads(
            (PROCESSED_DIR / "normalization_stats.json").read_text(encoding="utf-8")
        )

    def test_manifest_columns_and_counts(self) -> None:
        for df in (self.cleaned_df, self.train_df, self.val_df, self.test_df):
            self.assertEqual(list(df.columns), MANIFEST_COLUMNS)

        self.assertEqual(len(self.cleaned_df), 14034)
        included = self.cleaned_df[self.cleaned_df["included"]]
        excluded = self.cleaned_df[~self.cleaned_df["included"]]
        self.assertEqual(len(included), 14006)
        self.assertEqual(len(excluded), 28)

        reasons = excluded["exclusion_reason"].value_counts().to_dict()
        self.assertEqual(
            reasons,
            {
                "manual_review_conflicting_labels": 20,
                "exclude_redundant_train_copy": 5,
                "exclude_from_train_leakage": 3,
            },
        )
        self.assertEqual(len(self.train_df) + len(self.val_df), len(included))
        self.assertEqual(len(self.train_df), 11204)
        self.assertEqual(len(self.val_df), 2802)
        self.assertEqual(len(self.test_df), 3000)

    def test_stratified_class_proportions_and_valid_labels(self) -> None:
        for df in (self.train_df, self.val_df, self.test_df):
            self.assertEqual(set(df["class_name"].unique()), set(EXPECTED_CLASSES))
            self.assertTrue(df["class_index"].isin(range(6)).all())
            for _, row in df.iterrows():
                self.assertEqual(row["class_index"], CLASS_TO_IDX[row["class_name"]])

        train_props = self.train_df["class_index"].value_counts(normalize=True).sort_index()
        val_props = self.val_df["class_index"].value_counts(normalize=True).sort_index()
        max_diff = float((train_props - val_props).abs().max())
        self.assertLess(max_diff, 0.002)

    def test_no_path_or_hash_overlap_and_no_seg_pred(self) -> None:
        for df in (self.cleaned_df, self.train_df, self.val_df, self.test_df):
            self.assertFalse(df["image_path"].str.contains("seg_pred").any())

        train_paths = set(self.train_df["image_path"])
        val_paths = set(self.val_df["image_path"])
        test_paths = set(self.test_df["image_path"])
        self.assertTrue(train_paths.isdisjoint(val_paths))
        self.assertTrue(train_paths.isdisjoint(test_paths))
        self.assertTrue(val_paths.isdisjoint(test_paths))

        train_hashes = {sha256_file(Path(p)) for p in train_paths}
        val_hashes = {sha256_file(Path(p)) for p in val_paths}
        test_hashes = {sha256_file(Path(p)) for p in test_paths}
        self.assertEqual(len(train_hashes), len(self.train_df))
        self.assertEqual(len(val_hashes), len(self.val_df))
        self.assertEqual(len(test_hashes), len(self.test_df))
        self.assertTrue(train_hashes.isdisjoint(val_hashes))
        self.assertTrue(train_hashes.isdisjoint(test_hashes))
        self.assertTrue(val_hashes.isdisjoint(test_hashes))

    def test_normalization_stats_from_train_only(self) -> None:
        self.assertEqual(self.norm_stats["computed_on"], "train_fold_only")
        self.assertEqual(self.norm_stats["num_train_images"], len(self.train_df))
        self.assertEqual(len(self.norm_stats["mean"]), 3)
        self.assertEqual(len(self.norm_stats["std"]), 3)
        for val in self.norm_stats["mean"] + self.norm_stats["std"]:
            self.assertGreater(val, 0.0)
            self.assertLess(val, 1.0)

    def test_pillow_resize_and_rgb_conversion_on_sample_images(self) -> None:
        for rel_path in self.train_df["image_path"].head(20):
            with Image.open(rel_path) as img:
                resized = img.convert("RGB").resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
                arr = np.asarray(resized)
            self.assertEqual(arr.shape, (150, 150, 3))

    def test_pytorch_modules_parse_cleanly(self) -> None:
        for module_path in ("src/data/transforms.py", "src/data/dataset.py"):
            source = Path(module_path).read_text(encoding="utf-8")
            ast.parse(source)


@unittest.skipUnless(TORCH_AVAILABLE, "torch and torchvision are not installed in .venv")
class TestPyTorchPipeline(unittest.TestCase):
    """PyTorch tensor, transform, Dataset, and DataLoader tests."""

    def test_augmentation_only_on_train_transform(self) -> None:
        from torchvision import transforms as T
        from src.data.transforms import build_eval_transform, build_train_transform

        train_tf = build_train_transform([0.43, 0.46, 0.45], [0.27, 0.27, 0.30])
        eval_tf = build_eval_transform([0.43, 0.46, 0.45], [0.27, 0.27, 0.30])

        train_types = tuple(type(t) for t in train_tf.transforms)
        eval_types = tuple(type(t) for t in eval_tf.transforms)
        self.assertIn(T.RandomHorizontalFlip, train_types)
        self.assertIn(T.RandomRotation, train_types)
        self.assertNotIn(T.RandomHorizontalFlip, eval_types)
        self.assertNotIn(T.RandomRotation, eval_types)
        self.assertNotIn(T.ColorJitter, eval_types)

    def test_dataset_and_dataloaders_batches(self) -> None:
        import torch
        from src.data.dataset import DataLoaderConfig, IntelImageDataset, create_dataloaders

        cfg = DataLoaderConfig(batch_size=8, eval_batch_size=8, num_workers=0)
        train_loader, val_loader, test_loader = create_dataloaders(cfg)

        self.assertIsInstance(train_loader.dataset, IntelImageDataset)
        x_train, y_train = next(iter(train_loader))
        x_val, y_val = next(iter(val_loader))
        x_test, y_test = next(iter(test_loader))

        for x, y in ((x_train, y_train), (x_val, y_val), (x_test, y_test)):
            self.assertEqual(tuple(x.shape), (8, 3, 150, 150))
            self.assertEqual(tuple(y.shape), (8,))
            self.assertTrue(torch.all((y >= 0) & (y < 6)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
