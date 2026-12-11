"""
Custom Convolutional Neural Network trained from scratch for GTSRB
43-class traffic sign classification.

Architecture overview (Input: 3 x 224 x 224 -> Output: 43 raw logits):
- 5 progressive convolutional stages (32 -> 64 -> 128 -> 256 -> 256 channels)
- Each conv layer uses 3x3 kernels, BatchNorm2d, and ReLU activation
- MaxPool2d(2, 2) halves spatial resolution at each stage (224 -> 112 -> 56 -> 28 -> 14 -> 7)
- Mild spatial Dropout2d in deeper stages + Dropout in the dense head
- AdaptiveAvgPool2d((1, 1)) reduces (256, 7, 7) to a compact 256-dim descriptor
- Two-layer fully connected classification head outputting 43 unnormalized logits
"""

from __future__ import annotations

from typing import Any, Dict, Sequence, Tuple

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """Two stacked 3x3 Conv-BatchNorm-ReLU layers followed by 2x2 MaxPooling."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_convs: int = 2,
        spatial_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        layers = []
        current_in = in_channels
        for _ in range(num_convs):
            layers.extend([
                nn.Conv2d(current_in, out_channels, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
            ])
            current_in = out_channels

        layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
        if spatial_dropout > 0.0:
            layers.append(nn.Dropout2d(p=spatial_dropout))

        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class CustomTrafficSignCNN(nn.Module):
    """
    Scratch-trained CNN tailored for 43-class GTSRB traffic sign classification.

    Note: `forward()` returns raw unnormalized logits for direct compatibility
    with `nn.CrossEntropyLoss`. Use `predict_proba()` to obtain Softmax
    probabilities during inference.
    """

    def __init__(
        self,
        num_classes: int = 43,
        in_channels: int = 3,
        channels: Sequence[int] = (32, 64, 128, 256, 256),
        fc_hidden_dim: int = 256,
        conv_dropout: float = 0.10,
        classifier_dropout: float = 0.40,
    ) -> None:
        super().__init__()
        if len(channels) != 5:
            raise ValueError(f"Expected 5 stage channel widths, received {len(channels)}.")

        self.num_classes = int(num_classes)
        self.in_channels = int(in_channels)
        self.channels: Tuple[int, ...] = tuple(int(c) for c in channels)
        self.fc_hidden_dim = int(fc_hidden_dim)
        self.conv_dropout = float(conv_dropout)
        self.classifier_dropout = float(classifier_dropout)

        c1, c2, c3, c4, c5 = self.channels
        self.features = nn.Sequential(
            ConvBlock(self.in_channels, c1, num_convs=2, spatial_dropout=0.0),
            ConvBlock(c1, c2, num_convs=2, spatial_dropout=self.conv_dropout * 0.5),
            ConvBlock(c2, c3, num_convs=2, spatial_dropout=self.conv_dropout),
            ConvBlock(c3, c4, num_convs=2, spatial_dropout=self.conv_dropout),
            ConvBlock(c4, c5, num_convs=1, spatial_dropout=0.0),
        )

        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=self.classifier_dropout),
            nn.Linear(c5, self.fc_hidden_dim, bias=False),
            nn.BatchNorm1d(self.fc_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=self.classifier_dropout),
            nn.Linear(self.fc_hidden_dim, self.num_classes),
        )

        self._initialize_weights()

    def _initialize_weights(self) -> None:
        """Apply Kaiming (He) normal initialization suited for ReLU activations."""
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, (nn.BatchNorm2d, nn.BatchNorm1d)):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, mode="fan_in", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        logits = self.classifier(x)
        return logits

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Compute Softmax class probabilities for inference."""
        return torch.softmax(self.forward(x), dim=1)

    def get_config(self) -> Dict[str, Any]:
        """Return serializable architecture hyperparameters for checkpointing."""
        return {
            "architecture": "CustomTrafficSignCNN",
            "pretrained": False,
            "num_classes": self.num_classes,
            "in_channels": self.in_channels,
            "channels": list(self.channels),
            "fc_hidden_dim": self.fc_hidden_dim,
            "conv_dropout": self.conv_dropout,
            "classifier_dropout": self.classifier_dropout,
        }
