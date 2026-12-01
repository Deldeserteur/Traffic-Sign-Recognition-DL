"""
Domain-safe data augmentation configuration and builders for GTSRB traffic signs.

Augmentation is applied strictly to the training split. Geometric transforms
that alter traffic sign semantics (such as horizontal or vertical flips) are
disabled by default.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

from torchvision import transforms as T
from torchvision.transforms import InterpolationMode


@dataclass(frozen=True)
class AugmentationConfig:
    """Configurable parameters for training-only traffic sign augmentation."""

    enabled: bool = True
    rotation_degrees: float = 12.0
    translate: Tuple[float, float] = (0.08, 0.08)
    scale: Tuple[float, float] = (0.90, 1.10)
    shear_degrees: float = 5.0
    brightness: float = 0.25
    contrast: float = 0.25
    saturation: float = 0.15
    hue: float = 0.02
    # Disabled by default: flipping changes the meaning of directional signs and digits
    horizontal_flip: bool = False
    vertical_flip: bool = False

    def to_dict(self) -> Dict[str, Any]:
        """Serialize augmentation settings to a JSON-compatible dictionary."""
        data = asdict(self)
        data["translate"] = list(self.translate)
        data["scale"] = list(self.scale)
        return data


def build_train_augmentations(
    config: Optional[AugmentationConfig] = None,
    interpolation: InterpolationMode = InterpolationMode.BILINEAR,
) -> List[Any]:
    """
    Construct the list of Torchvision augmentation transforms for training data.

    Uses a single RandomAffine transform for geometric perturbations (rotation,
    translation, scale, and shear) to avoid repeated interpolation blur,
    followed by controlled ColorJitter for illumination and contrast changes.
    """
    cfg = config if config is not None else AugmentationConfig()
    if not cfg.enabled:
        return []

    ops: List[Any] = [
        T.RandomAffine(
            degrees=cfg.rotation_degrees,
            translate=cfg.translate,
            scale=cfg.scale,
            shear=cfg.shear_degrees,
            interpolation=interpolation,
        ),
        T.ColorJitter(
            brightness=cfg.brightness,
            contrast=cfg.contrast,
            saturation=cfg.saturation,
            hue=cfg.hue,
        ),
    ]

    if cfg.horizontal_flip:
        ops.append(T.RandomHorizontalFlip(p=0.5))
    if cfg.vertical_flip:
        ops.append(T.RandomVerticalFlip(p=0.5))

    return ops
