"""
Utility functions for reproducibility, hardware detection, environment
diagnostics, directory setup, JSON persistence, and secure Kaggle checks.
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import os
import platform
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch

from src.config import PATHS, PathConfig


def is_colab() -> bool:
    """Return True if executing inside Google Colab."""
    return "google.colab" in sys.modules


def seed_everything(seed: int = 42, deterministic: bool = True) -> None:
    """
    Configure random seeds across Python, NumPy, and PyTorch (CPU & CUDA).

    Parameters
    ----------
    seed : int
        Master random seed used across all pseudo-random number generators.
    deterministic : bool
        When True, forces cuDNN to select deterministic convolution algorithms
        and disables auto-tuning (`cudnn.benchmark = False`). This improves
        experimental reproducibility at a modest runtime cost.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        # warn_only=True avoids hard crashes for rare GPU ops lacking deterministic kernels
        torch.use_deterministic_algorithms(True, warn_only=True)
    else:
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True


def get_device(verbose: bool = True) -> torch.device:
    """
    Automatically select CUDA GPU when available, falling back to CPU otherwise.

    Returns
    -------
    torch.device
        Active computation device (`cuda` or `cpu`).
    """
    if torch.cuda.is_available():
        device = torch.device("cuda")
        if verbose:
            idx = torch.cuda.current_device()
            props = torch.cuda.get_device_properties(idx)
            vram_gb = props.total_memory / (1024 ** 3)
            print(
                f"[Device] Using CUDA GPU: {props.name} "
                f"(VRAM: {vram_gb:.2f} GB, Compute Capability: {props.major}.{props.minor})"
            )
    else:
        device = torch.device("cpu")
        if verbose:
            print(f"[Device] CUDA not available. Using CPU ({os.cpu_count()} logical cores).")
    return device


def _get_package_version(module_name: str) -> str:
    """Safely retrieve an installed package version without crashing if missing."""
    if importlib.util.find_spec(module_name) is None:
        return "NOT INSTALLED"
    try:
        mod = importlib.import_module(module_name)
        return str(getattr(mod, "__version__", "installed (version unknown)"))
    except Exception as exc:  # pragma: no cover - defensive reporting
        return f"ERROR ({type(exc).__name__}: {exc})"


def collect_environment_info() -> Dict[str, Any]:
    """
    Collect comprehensive software and hardware metadata for reproducibility logs.
    """
    cuda_available = torch.cuda.is_available()
    gpu_info: Optional[Dict[str, Any]] = None

    if cuda_available:
        idx = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(idx)
        gpu_info = {
            "device_index": idx,
            "name": props.name,
            "total_vram_gb": round(props.total_memory / (1024 ** 3), 2),
            "compute_capability": f"{props.major}.{props.minor}",
            "multi_processor_count": props.multi_processor_count,
            "cuda_runtime_version": torch.version.cuda,
            "cudnn_version": torch.backends.cudnn.version(),
        }

    packages = {
        "torch": _get_package_version("torch"),
        "torchvision": _get_package_version("torchvision"),
        "numpy": _get_package_version("numpy"),
        "pandas": _get_package_version("pandas"),
        "matplotlib": _get_package_version("matplotlib"),
        "seaborn": _get_package_version("seaborn"),
        "scikit-learn": _get_package_version("sklearn"),
        "Pillow": _get_package_version("PIL"),
        "tqdm": _get_package_version("tqdm"),
        "kaggle": _get_package_version("kaggle"),
        "gradio": _get_package_version("gradio"),
    }

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "runtime_environment": "Google Colab" if is_colab() else "Local",
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "cpu_logical_cores": os.cpu_count(),
        "cuda_available": cuda_available,
        "pytorch_cuda_build": torch.version.cuda,
        "gpu": gpu_info,
        "packages": packages,
    }


def print_environment_report(info: Dict[str, Any]) -> None:
    """Pretty-print the dictionary returned by `collect_environment_info()`."""
    sep = "=" * 72
    print(sep)
    print("ENVIRONMENT & HARDWARE VERIFICATION REPORT")
    print(sep)
    print(f"Timestamp (UTC)    : {info['timestamp_utc']}")
    print(f"Runtime            : {info['runtime_environment']}")
    print(f"Operating System   : {info['os']}")
    print(f"Python Version     : {info['python_version']}")
    print(f"CPU Logical Cores  : {info['cpu_logical_cores']}")
    print(f"CUDA Available     : {info['cuda_available']}")
    print(f"PyTorch CUDA Build : {info['pytorch_cuda_build']}")

    if info["gpu"] is not None:
        gpu = info["gpu"]
        print(f"GPU Model          : {gpu['name']}")
        print(f"GPU VRAM           : {gpu['total_vram_gb']} GB")
        print(f"Compute Capability : {gpu['compute_capability']}")
        print(f"cuDNN Version      : {gpu['cudnn_version']}")
    else:
        print("GPU Model          : None detected by PyTorch (running on CPU)")

    print("-" * 72)
    print("Library Versions:")
    for pkg, ver in info["packages"].items():
        status = "OK" if ver != "NOT INSTALLED" and not ver.startswith("ERROR") else "MISSING"
        print(f"  {pkg:<15s}: {ver:<20s} [{status}]")
    print(sep)


def ensure_project_directories(paths: PathConfig = PATHS) -> None:
    """Create all project output, checkpoint, and report directories if absent."""
    dirs = [
        paths.outputs_dir,
        paths.figures_dir,
        paths.metrics_dir,
        paths.predictions_dir,
        paths.confusion_matrices_dir,
        paths.checkpoints_dir,
        paths.reports_dir,
    ]
    for directory in dirs:
        directory.mkdir(parents=True, exist_ok=True)


def verify_kaggle_credentials() -> Dict[str, Any]:
    """
    Check whether Kaggle API credentials are configured without reading or
    exposing any secret token contents.
    """
    kaggle_json_path = Path.home() / ".kaggle" / "kaggle.json"
    env_configured = bool(os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"))
    file_configured = kaggle_json_path.is_file()

    return {
        "configured": file_configured or env_configured,
        "kaggle_json_exists": file_configured,
        "kaggle_json_path": str(kaggle_json_path),
        "env_vars_set": env_configured,
    }


def save_json(data: Dict[str, Any], filepath: Path) -> None:
    """Serialize a dictionary to UTF-8 formatted JSON, creating parent dirs."""
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with filepath.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def load_json(filepath: Path) -> Dict[str, Any]:
    """Load a UTF-8 JSON file into a Python dictionary."""
    with Path(filepath).open("r", encoding="utf-8") as f:
        return json.load(f)
