"""
Central configuration module for the GTSRB Traffic Sign Recognition project.

Stores reproducible random seeds, directory paths (compatible with both local
VS Code and Google Colab), dataset metadata, normalization statistics, and
official GTSRB class names.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Tuple


def get_project_root() -> Path:
    """Return the absolute path to the project root directory."""
    return Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class PathConfig:
    """Structured filesystem paths for artifacts, checkpoints, and data."""

    project_root: Path = field(default_factory=get_project_root)
    # Dataset is stored outside version control (ignored by .gitignore)
    data_dir: Path = field(default_factory=lambda: get_project_root() / "data" / "gtsrb")
    outputs_dir: Path = field(default_factory=lambda: get_project_root() / "outputs")
    figures_dir: Path = field(default_factory=lambda: get_project_root() / "outputs" / "figures")
    metrics_dir: Path = field(default_factory=lambda: get_project_root() / "outputs" / "metrics")
    predictions_dir: Path = field(default_factory=lambda: get_project_root() / "outputs" / "predictions")
    confusion_matrices_dir: Path = field(
        default_factory=lambda: get_project_root() / "outputs" / "confusion_matrices"
    )
    checkpoints_dir: Path = field(default_factory=lambda: get_project_root() / "checkpoints")
    reports_dir: Path = field(default_factory=lambda: get_project_root() / "reports")


@dataclass(frozen=True)
class ExperimentConfig:
    """Core experimental constants and default hyperparameters."""

    # Reproducibility
    seed: int = 42
    deterministic: bool = True

    # Dataset metadata
    kaggle_dataset_slug: str = "meowmeowmeowmeowmeow/gtsrb-german-traffic-sign"
    num_classes: int = 43
    val_split_ratio: float = 0.20  # Stratified 80/20 split of official training set

    # Image resolutions
    pretrained_image_size: int = 224  # Standard input size for ImageNet ResNet18 / MobileNetV2
    custom_cnn_image_size: int = 64   # Compact resolution suited for scratch CNN (adjustable in Phase 3)

    # Standard ImageNet channel normalization statistics (RGB order)
    imagenet_mean: Tuple[float, float, float] = (0.485, 0.456, 0.406)
    imagenet_std: Tuple[float, float, float] = (0.229, 0.224, 0.225)

    # Default DataLoader & training baselines (tuned in Phase 4)
    batch_size: int = 64
    num_workers: int = 2


# Official 43 GTSRB class ID -> human-readable traffic sign name mapping
GTSRB_CLASS_NAMES: Dict[int, str] = {
    0: "Speed limit (20km/h)",
    1: "Speed limit (30km/h)",
    2: "Speed limit (50km/h)",
    3: "Speed limit (60km/h)",
    4: "Speed limit (70km/h)",
    5: "Speed limit (80km/h)",
    6: "End of speed limit (80km/h)",
    7: "Speed limit (100km/h)",
    8: "Speed limit (120km/h)",
    9: "No passing",
    10: "No passing for vehicles over 3.5 metric tons",
    11: "Right-of-way at the next intersection",
    12: "Priority road",
    13: "Yield",
    14: "Stop",
    15: "No vehicles",
    16: "Vehicles over 3.5 metric tons prohibited",
    17: "No entry",
    18: "General caution",
    19: "Dangerous curve to the left",
    20: "Dangerous curve to the right",
    21: "Double curve",
    22: "Bumpy road",
    23: "Slippery road",
    24: "Road narrows on the right",
    25: "Road work",
    26: "Traffic signals",
    27: "Pedestrians",
    28: "Children crossing",
    29: "Bicycles crossing",
    30: "Beware of ice/snow",
    31: "Wild animals crossing",
    32: "End of all speed and passing limits",
    33: "Turn right ahead",
    34: "Turn left ahead",
    35: "Ahead only",
    36: "Go straight or right",
    37: "Go straight or left",
    38: "Keep right",
    39: "Keep left",
    40: "Roundabout mandatory",
    41: "End of no passing",
    42: "End of no passing by vehicles over 3.5 metric tons",
}

PATHS = PathConfig()
CONFIG = ExperimentConfig()
