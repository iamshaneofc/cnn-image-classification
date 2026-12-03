"""Unit and verification tests for the custom CNN architecture."""

from __future__ import annotations

import ast
import importlib.util
import unittest
from pathlib import Path

TORCH_AVAILABLE = importlib.util.find_spec("torch") is not None


class TestModelStaticChecks(unittest.TestCase):
    """Static checks runnable even before PyTorch is installed."""

    def test_model_modules_parse_cleanly(self) -> None:
        for path in ("src/models/cnn.py", "src/models/__init__.py"):
            source = Path(path).read_text(encoding="utf-8")
            ast.parse(source)

    def test_no_pretrained_or_transfer_learning_imports(self) -> None:
        source = Path("src/models/cnn.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        imported_modules: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported_modules.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported_modules.append(node.module)

        for mod in imported_modules:
            self.assertNotIn("torchvision.models", mod)
            self.assertNotIn("timm", mod)
        self.assertNotIn("pretrained", source.lower())
        self.assertNotIn("softmax", source.lower())


@unittest.skipUnless(TORCH_AVAILABLE, "torch is not installed in .venv")
class TestIntelSceneCNNRuntime(unittest.TestCase):
    """Runtime PyTorch forward, backward, and parameter checks."""

    def test_forward_shape_and_raw_logits(self) -> None:
        import torch
        from src.models import IntelSceneCNN, count_trainable_parameters

        model = IntelSceneCNN(num_classes=6)
        x = torch.randn(4, 3, 150, 150)
        logits = model(x)

        self.assertEqual(tuple(logits.shape), (4, 6))
        # Raw logits are not normalized into probabilities summing to 1.
        row_sums = logits.sum(dim=1)
        self.assertFalse(torch.allclose(row_sums, torch.ones_like(row_sums)))
        self.assertGreater(count_trainable_parameters(model), 0)

    def test_backward_pass_populates_gradients(self) -> None:
        import torch
        from src.models import IntelSceneCNN

        model = IntelSceneCNN(num_classes=6)
        model.train()
        x = torch.randn(2, 3, 150, 150)
        logits = model(x)
        loss = logits.sum()
        loss.backward()

        grads = [p.grad for p in model.parameters() if p.requires_grad]
        self.assertTrue(all(g is not None for g in grads))

    def test_configurable_num_classes(self) -> None:
        import torch
        from src.models import IntelSceneCNN

        model = IntelSceneCNN(num_classes=4, dropout=0.25)
        x = torch.randn(2, 3, 150, 150)
        self.assertEqual(tuple(model(x).shape), (2, 4))


if __name__ == "__main__":
    unittest.main(verbosity=2)
