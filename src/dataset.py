"""
Dataset metadata discovery, stratified splitting, leakage auditing, PyTorch
Dataset implementation, and DataLoader builders for GTSRB.
"""

from __future__ import annotations

import hashlib
import random
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".ppm", ".bmp", ".tif", ".tiff", ".webp"}
TRACK_PATTERN = re.compile(r"^(\d+)_(\d+)_(\d+)$")


def _find_column(columns: List[str], candidates: List[str]) -> Optional[str]:
    lower_map = {c.lower(): c for c in columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


def discover_dataset_csvs(
    raw_data_dir: Path,
) -> Tuple[Dict[str, Tuple[Path, pd.DataFrame]], List[Dict[str, Any]]]:
    """
    Discover and parse CSV files under `raw_data_dir` without assuming directory
    layout. Processes shallowest paths first so top-level split CSVs take
    precedence, and records empty or unparseable CSVs explicitly.
    """
    raw_data_dir = Path(raw_data_dir)
    if not raw_data_dir.is_dir():
        raise FileNotFoundError(
            f"Raw dataset directory does not exist: {raw_data_dir}. "
            "Run Phase 2 (02_dataset_exploration.ipynb) first to download the dataset."
        )

    csv_files = sorted(
        raw_data_dir.rglob("*.csv"),
        key=lambda p: (len(p.relative_to(raw_data_dir).parts), str(p).lower()),
    )

    discovered: Dict[str, Tuple[Path, pd.DataFrame]] = {}
    unreadable: List[Dict[str, Any]] = []

    for csv_path in csv_files:
        rel_name = csv_path.relative_to(raw_data_dir).as_posix()
        size_bytes = csv_path.stat().st_size
        try:
            df = pd.read_csv(csv_path)
        except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as exc:
            unreadable.append({
                "relative_path": rel_name,
                "size_bytes": int(size_bytes),
                "error": f"{type(exc).__name__}: {exc}",
            })
            continue

        key = csv_path.name.lower()
        if key not in discovered:
            discovered[key] = (csv_path, df)

    return discovered, unreadable


def _load_split_from_discovered(
    split_name: str,
    discovered_csvs: Dict[str, Tuple[Path, pd.DataFrame]],
    raw_data_dir: Path,
) -> pd.DataFrame:
    """Resolve a dataset split from discovered CSV metadata or class folders."""
    csv_key = f"{split_name}.csv"

    if csv_key in discovered_csvs:
        csv_path, raw_df = discovered_csvs[csv_key]
        df = raw_df.copy()
        path_col = _find_column(list(df.columns), ["Path", "Filename", "Image", "file_path"])
        label_col = _find_column(list(df.columns), ["ClassId", "Class", "Label", "target"])

        if path_col is None:
            raise ValueError(f"{csv_path.name} has no recognizable image path column.")

        base_dir = csv_path.parent
        df["raw_rel_path"] = df[path_col].astype(str).str.replace("\\", "/", regex=False)
        df["abs_path"] = df["raw_rel_path"].apply(lambda p: str((base_dir / Path(p)).resolve()))
        df["file_exists"] = df["abs_path"].apply(lambda p: Path(p).is_file())
        df["split"] = split_name
        df["source"] = csv_path.relative_to(raw_data_dir).as_posix()
        df["class_id"] = pd.to_numeric(df[label_col], errors="coerce") if label_col is not None else np.nan
        return df

    candidate_dirs = [p for p in raw_data_dir.iterdir() if p.is_dir() and p.name.lower() == split_name]
    if not candidate_dirs:
        return pd.DataFrame(
            columns=["raw_rel_path", "abs_path", "file_exists", "split", "source", "class_id"]
        )

    split_dir = candidate_dirs[0]
    rows = []
    for img_path in sorted(split_dir.rglob("*")):
        if img_path.is_file() and img_path.suffix.lower() in IMAGE_EXTENSIONS:
            parent_name = img_path.parent.name
            class_id = int(parent_name) if parent_name.isdigit() else np.nan
            rows.append({
                "raw_rel_path": img_path.relative_to(raw_data_dir).as_posix(),
                "abs_path": str(img_path.resolve()),
                "file_exists": True,
                "split": split_name,
                "source": f"{split_dir.name}/ (folder scan)",
                "class_id": class_id,
            })
    return pd.DataFrame(rows)


def load_gtsrb_metadata(
    raw_data_dir: Path,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """
    Load the official GTSRB training and test split metadata separately without
    modifying raw dataset files.
    """
    raw_data_dir = Path(raw_data_dir)
    discovered_csvs, unreadable_csvs = discover_dataset_csvs(raw_data_dir)

    train_df = _load_split_from_discovered("train", discovered_csvs, raw_data_dir)
    test_df = _load_split_from_discovered("test", discovered_csvs, raw_data_dir)

    if train_df.empty:
        raise RuntimeError(
            f"No training records found under {raw_data_dir}. "
            "Verify that Phase 2 downloaded and extracted the dataset completely."
        )

    discovery_info = {
        "raw_data_dir": str(raw_data_dir),
        "discovered_csvs": {k: v[0].relative_to(raw_data_dir).as_posix() for k, v in discovered_csvs.items()},
        "unreadable_csvs": unreadable_csvs,
        "train_source": str(train_df["source"].iloc[0]),
        "test_source": str(test_df["source"].iloc[0]) if not test_df.empty else None,
        "test_has_labels": bool((not test_df.empty) and test_df["class_id"].notna().all()),
    }
    return train_df, test_df, discovery_info


def validate_metadata_split(df: pd.DataFrame, expected_num_classes: int = 43) -> Dict[str, Any]:
    """Validate file paths and integer class labels for a split DataFrame."""
    missing_paths = int((~df["file_exists"]).sum())
    missing_labels = int(df["class_id"].isna().sum())
    valid_labels = df["class_id"].dropna()
    non_integer = int((valid_labels % 1 != 0).sum())
    out_of_range = int(((valid_labels < 0) | (valid_labels >= expected_num_classes)).sum())
    unique_classes = sorted(valid_labels.astype(int).unique().tolist())

    return {
        "total_records": int(len(df)),
        "missing_paths": missing_paths,
        "missing_labels": missing_labels,
        "non_integer_labels": non_integer,
        "out_of_range_labels": out_of_range,
        "num_unique_classes": len(unique_classes),
        "min_class_id": min(unique_classes) if unique_classes else None,
        "max_class_id": max(unique_classes) if unique_classes else None,
        "is_valid_for_classification": (
            missing_paths == 0
            and missing_labels == 0
            and non_integer == 0
            and out_of_range == 0
            and len(unique_classes) == expected_num_classes
        ),
    }


def create_stratified_split(
    train_df: pd.DataFrame,
    val_size: float = 0.20,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Create a reproducible stratified train/validation split from the official
    training set, preserving per-class proportions.
    """
    clean_df = train_df.copy()
    clean_df["class_id"] = clean_df["class_id"].astype(int)

    train_split_df, val_split_df = train_test_split(
        clean_df,
        test_size=val_size,
        stratify=clean_df["class_id"],
        random_state=seed,
    )
    train_split_df = train_split_df.reset_index(drop=True)
    val_split_df = val_split_df.reset_index(drop=True)
    return train_split_df, val_split_df


def _extract_track_id(path_str: str) -> Optional[str]:
    """Extract `<class>_<track>` identifier from GTSRB filename pattern if present."""
    stem = Path(path_str).stem
    match = TRACK_PATTERN.match(stem)
    if match:
        return f"{match.group(1)}_{match.group(2)}"
    return None


def _md5_file(path_str: str) -> str:
    h = hashlib.md5()
    with open(path_str, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def investigate_split_leakage_risk(
    train_split_df: pd.DataFrame,
    val_split_df: pd.DataFrame,
    test_df: Optional[pd.DataFrame] = None,
    check_file_hashes: bool = True,
) -> Dict[str, Any]:
    """
    Audit potential data leakage across train, validation, and official test splits:
    1. Exact file-path overlap across splits.
    2. Exact file-content (MD5) duplicates across splits.
    3. Shared GTSRB video-track IDs (`<class>_<track>`) between train and validation.
    """
    train_paths = set(train_split_df["abs_path"])
    val_paths = set(val_split_df["abs_path"])
    test_paths = set(test_df["abs_path"]) if (test_df is not None and not test_df.empty) else set()

    report: Dict[str, Any] = {
        "train_val_path_overlap": len(train_paths.intersection(val_paths)),
        "train_test_path_overlap": len(train_paths.intersection(test_paths)),
        "val_test_path_overlap": len(val_paths.intersection(test_paths)),
    }

    # Check GTSRB physical sign track IDs when filenames follow <class>_<track>_<frame>
    train_tracks = {t for t in train_split_df["abs_path"].map(_extract_track_id) if t is not None}
    val_tracks = {t for t in val_split_df["abs_path"].map(_extract_track_id) if t is not None}
    shared_tracks = train_tracks.intersection(val_tracks)

    report["train_unique_tracks"] = len(train_tracks)
    report["val_unique_tracks"] = len(val_tracks)
    report["shared_train_val_tracks"] = len(shared_tracks)

    if check_file_hashes:
        train_hashes = set(train_split_df["abs_path"].map(_md5_file))
        val_hashes = set(val_split_df["abs_path"].map(_md5_file))
        report["train_val_exact_md5_overlap"] = len(train_hashes.intersection(val_hashes))
        if test_paths:
            test_hashes = set(test_df["abs_path"].map(_md5_file))
            report["train_test_exact_md5_overlap"] = len(train_hashes.intersection(test_hashes))
            report["val_test_exact_md5_overlap"] = len(val_hashes.intersection(test_hashes))
        else:
            report["train_test_exact_md5_overlap"] = None
            report["val_test_exact_md5_overlap"] = None

    return report


class GTSRBDataset(Dataset):
    """
    Memory-efficient PyTorch Dataset for GTSRB that loads images lazily from disk
    and converts them to RGB before applying Torchvision transforms.
    """

    def __init__(
        self,
        dataframe: pd.DataFrame,
        transform: Optional[Callable] = None,
        has_labels: bool = True,
    ) -> None:
        self.paths: List[str] = dataframe["abs_path"].astype(str).tolist()
        self.transform = transform
        self.has_labels = has_labels and ("class_id" in dataframe.columns) and dataframe["class_id"].notna().all()
        self.labels: Optional[List[int]] = (
            dataframe["class_id"].astype(int).tolist() if self.has_labels else None
        )

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int]:
        img_path = self.paths[index]
        with Image.open(img_path) as img:
            rgb_img = img.convert("RGB")

        image_out = self.transform(rgb_img) if self.transform is not None else rgb_img
        label = int(self.labels[index]) if self.labels is not None else -1
        return image_out, label


def seed_worker(worker_id: int) -> None:
    """Seed NumPy and Python RNGs deterministically inside each DataLoader worker."""
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def create_dataloaders(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: Optional[pd.DataFrame],
    train_transform: Callable,
    eval_transform: Callable,
    batch_size: int = 32,
    num_workers: int = 2,
    pin_memory: Optional[bool] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Create PyTorch Datasets and DataLoaders for train, validation, and official test splits.

    Shuffling is enabled strictly for training; validation and test loaders preserve
    deterministic ordering without dropping any samples.
    """
    use_pin_memory = torch.cuda.is_available() if pin_memory is None else bool(pin_memory)
    train_generator = torch.Generator()
    train_generator.manual_seed(seed)

    train_dataset = GTSRBDataset(train_df, transform=train_transform, has_labels=True)
    val_dataset = GTSRBDataset(val_df, transform=eval_transform, has_labels=True)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=use_pin_memory,
        worker_init_fn=seed_worker,
        generator=train_generator,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=use_pin_memory,
        drop_last=False,
    )

    test_dataset = None
    test_loader = None
    if test_df is not None and not test_df.empty:
        test_has_labels = ("class_id" in test_df.columns) and test_df["class_id"].notna().all()
        test_dataset = GTSRBDataset(test_df, transform=eval_transform, has_labels=test_has_labels)
        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=use_pin_memory,
            drop_last=False,
        )

    return {
        "datasets": {"train": train_dataset, "val": val_dataset, "test": test_dataset},
        "loaders": {"train": train_loader, "val": val_loader, "test": test_loader},
        "config": {
            "batch_size": batch_size,
            "num_workers": num_workers,
            "pin_memory": use_pin_memory,
            "train_shuffle": True,
            "val_shuffle": False,
            "test_shuffle": False,
            "seed": seed,
        },
    }
