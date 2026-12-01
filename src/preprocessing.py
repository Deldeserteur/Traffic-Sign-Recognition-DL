"""
Image resizing, normalization, and Torchvision transform pipelines for GTSRB.

Provides consistent preprocessing for both the custom CNN (using statistics
computed strictly from the GTSRB training split) and pretrained ImageNet
architectures (ResNet18 and MobileNetV2, retrieving normalization directly from
their selected Torchvision weights).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from PIL import Image
from torchvision import models
from torchvision import transforms as T
from torchvision.transforms import InterpolationMode

from src.augmentation import AugmentationConfig, build_train_augmentations


@dataclass(frozen=True)
class NormalizationConfig:
    """RGB channel normalization specification."""

    name: str
    mean: Tuple[float, float, float]
    std: Tuple[float, float, float]
    source: str

    def to_dict(self) -> Dict[str, Any]:
        """Serialize normalization configuration to a JSON-compatible dictionary."""
        data = asdict(self)
        data["mean"] = [round(float(v), 6) for v in self.mean]
        data["std"] = [round(float(v), 6) for v in self.std]
        return data


def get_pretrained_normalization(model_name: str) -> NormalizationConfig:
    """
    Retrieve the exact normalization parameters associated with the default
    Torchvision ImageNet weights for a supported pretrained model.
    """
    key = model_name.lower().strip()
    weights_registry = {
        "resnet18": ("ResNet18_Weights.DEFAULT", models.ResNet18_Weights.DEFAULT),
        "mobilenetv2": ("MobileNet_V2_Weights.DEFAULT", models.MobileNet_V2_Weights.DEFAULT),
        "mobilenet_v2": ("MobileNet_V2_Weights.DEFAULT", models.MobileNet_V2_Weights.DEFAULT),
    }
    if key not in weights_registry:
        raise ValueError(
            f"Unsupported pretrained model '{model_name}'. "
            f"Expected one of: {sorted(weights_registry.keys())}"
        )

    weight_label, weights_enum = weights_registry[key]
    weight_transforms = weights_enum.transforms()
    mean = tuple(float(x) for x in weight_transforms.mean)
    std = tuple(float(x) for x in weight_transforms.std)

    return NormalizationConfig(
        name=f"{key}_imagenet",
        mean=mean,
        std=std,
        source=f"torchvision.models.{weight_label}.transforms()",
    )


def compute_channel_statistics(
    image_paths: Sequence[Union[str, Path]],
    image_size: int = 224,
    interpolation: Image.Resampling = Image.Resampling.BILINEAR,
    show_progress: bool = True,
) -> NormalizationConfig:
    """
    Compute per-channel RGB mean and standard deviation in [0, 1] scale using
    streaming accumulation over the provided image paths (training split only).
    """
    if len(image_paths) == 0:
        raise ValueError("Cannot compute channel statistics from an empty image list.")

    iterator = image_paths
    if show_progress:
        try:
            from tqdm.auto import tqdm
            iterator = tqdm(image_paths, desc="Computing training RGB stats")
        except ImportError:
            iterator = image_paths

    channel_sum = np.zeros(3, dtype=np.float64)
    channel_sq_sum = np.zeros(3, dtype=np.float64)
    total_pixels = 0

    for img_path in iterator:
        with Image.open(img_path) as img:
            rgb_img = img.convert("RGB").resize((image_size, image_size), resample=interpolation)
            arr = np.asarray(rgb_img, dtype=np.float32) / 255.0

        channel_sum += arr.sum(axis=(0, 1), dtype=np.float64)
        channel_sq_sum += np.square(arr).sum(axis=(0, 1), dtype=np.float64)
        total_pixels += arr.shape[0] * arr.shape[1]

    mean = channel_sum / total_pixels
    variance = np.maximum((channel_sq_sum / total_pixels) - (mean ** 2), 1e-12)
    std = np.sqrt(variance)

    return NormalizationConfig(
        name="gtsrb_train_rgb",
        mean=tuple(round(float(v), 6) for v in mean),
        std=tuple(round(float(v), 6) for v in std),
        source=f"Computed on {len(image_paths):,} training images at {image_size}x{image_size}",
    )


def build_transforms(
    image_size: int,
    normalization: NormalizationConfig,
    is_train: bool = False,
    augmentation_config: Optional[AugmentationConfig] = None,
    interpolation: InterpolationMode = InterpolationMode.BILINEAR,
) -> T.Compose:
    """
    Build a Torchvision transform pipeline for training or deterministic
    validation/test evaluation.

    Pipeline order:
    - Resize to (image_size, image_size) with bilinear interpolation
    - Training-only augmentations (when is_train=True)
    - Convert PIL Image to float32 tensor in [0.0, 1.0] (C, H, W)
    - Channel-wise normalization: (x - mean) / std
    """
    steps = [T.Resize((image_size, image_size), interpolation=interpolation)]

    if is_train:
        steps.extend(
            build_train_augmentations(
                config=augmentation_config,
                interpolation=interpolation,
            )
        )

    steps.extend([
        T.ToTensor(),
        T.Normalize(mean=normalization.mean, std=normalization.std),
    ])
    return T.Compose(steps)


def denormalize_tensor(
    tensor: torch.Tensor,
    mean: Sequence[float],
    std: Sequence[float],
) -> torch.Tensor:
    """
    Invert channel-wise normalization on a (C, H, W) image tensor and clamp to
    [0.0, 1.0] for visualization.
    """
    mean_t = torch.tensor(mean, dtype=tensor.dtype, device=tensor.device).view(-1, 1, 1)
    std_t = torch.tensor(std, dtype=tensor.dtype, device=tensor.device).view(-1, 1, 1)
    return torch.clamp(tensor * std_t + mean_t, 0.0, 1.0)
