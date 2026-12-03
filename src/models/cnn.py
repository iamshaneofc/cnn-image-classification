"""Custom lightweight CNN architecture for Intel Image Classification."""

from __future__ import annotations

import torch
from torch import nn


def _conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    """Create a Conv2d -> BatchNorm2d -> ReLU -> MaxPool2d block."""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(kernel_size=2, stride=2),
    )


class IntelSceneCNN(nn.Module):
    """Beginner-friendly custom CNN for 6-class 150x150 natural scene classification.

    Produces raw unnormalized logits of shape ``[B, num_classes]``.
    """

    def __init__(self, num_classes: int = 6, dropout: float = 0.5) -> None:
        super().__init__()
        if num_classes < 2:
            raise ValueError(f"num_classes must be >= 2, got {num_classes}")
        if not 0.0 <= dropout < 1.0:
            raise ValueError(f"dropout must be in [0.0, 1.0), got {dropout}")

        self.num_classes = num_classes

        # Input [B, 3, 150, 150] -> [B, 256, 9, 9] across 4 pooling stages
        channels = (3, 32, 64, 128, 256)
        self.features = nn.Sequential(
            *(_conv_block(channels[i], channels[i + 1]) for i in range(len(channels) - 1)),
            nn.AdaptiveAvgPool2d((4, 4)),
        )

        # Compact FC classification head (~1.44M total params; fits comfortably in 4 GB VRAM)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 4 * 4, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute raw class logits for an input batch of shape [B, 3, 150, 150]."""
        x = self.features(x)
        return self.classifier(x)


def count_trainable_parameters(model: nn.Module) -> int:
    """Return total number of trainable parameters in a PyTorch module."""
    return sum(param.numel() for param in model.parameters() if param.requires_grad)
