"""
Reusable model evaluation, efficiency benchmarking, and visualization utilities
for GTSRB traffic sign classification.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader


def count_parameters(model: nn.Module) -> Dict[str, int]:
    """Count total, trainable, and frozen model parameters."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total_params": int(total),
        "trainable_params": int(trainable),
        "non_trainable_params": int(total - trainable),
    }


def get_model_size_mb(
    model: nn.Module,
    checkpoint_path: Optional[Path] = None,
) -> Dict[str, Optional[float]]:
    """
    Compute the in-memory parameter/buffer footprint (MB) and, when provided,
    the saved checkpoint file size on disk (MB).
    """
    param_bytes = sum(p.nelement() * p.element_size() for p in model.parameters())
    buffer_bytes = sum(b.nelement() * b.element_size() for b in model.buffers())
    weights_mb = (param_bytes + buffer_bytes) / (1024 ** 2)

    ckpt_mb = None
    if checkpoint_path is not None and Path(checkpoint_path).is_file():
        ckpt_mb = Path(checkpoint_path).stat().st_size / (1024 ** 2)

    return {
        "weights_memory_mb": round(float(weights_mb), 3),
        "checkpoint_file_mb": round(float(ckpt_mb), 3) if ckpt_mb is not None else None,
    }


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    class_names: Dict[int, str],
    use_amp: bool = False,
) -> Dict[str, Any]:
    """
    Evaluate a trained model on a labeled DataLoader (validation or test).

    Computes overall accuracy, macro and weighted Precision/Recall/F1, per-class
    classification report, 43x43 confusion matrix, and top confused class pairs.
    """
    model = model.to(device)
    model.eval()
    criterion = nn.CrossEntropyLoss()
    amp_enabled = bool(use_amp and device.type == "cuda")

    all_targets: List[int] = []
    all_preds: List[int] = []
    all_confidences: List[float] = []
    running_loss = 0.0
    total = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
            logits = model(images)
            loss = criterion(logits, labels)

        probs = torch.softmax(logits.float(), dim=1)
        confidences, preds = probs.max(dim=1)

        batch_size = labels.size(0)
        running_loss += float(loss.item()) * batch_size
        total += batch_size

        all_targets.extend(labels.cpu().tolist())
        all_preds.extend(preds.cpu().tolist())
        all_confidences.extend(confidences.cpu().tolist())

    y_true = np.array(all_targets, dtype=np.int64)
    y_pred = np.array(all_preds, dtype=np.int64)
    y_conf = np.array(all_confidences, dtype=np.float32)

    class_ids = sorted(class_names.keys())
    target_names = [f"{cid:02d}: {class_names[cid]}" for cid in class_ids]

    avg_loss = running_loss / max(total, 1)
    acc = float(accuracy_score(y_true, y_pred))
    prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=class_ids, average="macro", zero_division=0
    )
    prec_weighted, rec_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=class_ids, average="weighted", zero_division=0
    )

    report_dict = classification_report(
        y_true,
        y_pred,
        labels=class_ids,
        target_names=target_names,
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        y_true,
        y_pred,
        labels=class_ids,
        target_names=target_names,
        digits=4,
        zero_division=0,
    )

    cm = confusion_matrix(y_true, y_pred, labels=class_ids)

    # Extract per-class metrics DataFrame
    per_class_rows = []
    for cid, label_str in zip(class_ids, target_names):
        entry = report_dict[label_str]
        per_class_rows.append({
            "class_id": cid,
            "class_name": class_names[cid],
            "precision": round(float(entry["precision"]), 4),
            "recall": round(float(entry["recall"]), 4),
            "f1_score": round(float(entry["f1-score"]), 4),
            "support": int(entry["support"]),
        })
    per_class_df = pd.DataFrame(per_class_rows)

    # Identify top off-diagonal confusions
    cm_offdiag = cm.copy()
    np.fill_diagonal(cm_offdiag, 0)
    confused_pairs = []
    flat_indices = np.argsort(cm_offdiag.ravel())[::-1]
    for flat_idx in flat_indices:
        count = int(cm_offdiag.ravel()[flat_idx])
        if count <= 0:
            break
        true_idx, pred_idx = np.unravel_index(flat_idx, cm_offdiag.shape)
        true_cid = class_ids[int(true_idx)]
        pred_cid = class_ids[int(pred_idx)]
        confused_pairs.append({
            "true_class_id": true_cid,
            "true_class_name": class_names[true_cid],
            "pred_class_id": pred_cid,
            "pred_class_name": class_names[pred_cid],
            "count": count,
        })
        if len(confused_pairs) >= 15:
            break

    return {
        "metrics": {
            "num_samples": int(total),
            "loss": round(float(avg_loss), 6),
            "accuracy": round(acc, 6),
            "precision_macro": round(float(prec_macro), 6),
            "recall_macro": round(float(rec_macro), 6),
            "f1_macro": round(float(f1_macro), 6),
            "precision_weighted": round(float(prec_weighted), 6),
            "recall_weighted": round(float(rec_weighted), 6),
            "f1_weighted": round(float(f1_weighted), 6),
            "mean_confidence": round(float(y_conf.mean()), 6),
        },
        "classification_report_dict": report_dict,
        "classification_report_text": report_text,
        "per_class_df": per_class_df,
        "confusion_matrix": cm,
        "top_confused_pairs": confused_pairs,
        "y_true": y_true,
        "y_pred": y_pred,
        "y_conf": y_conf,
    }


@torch.no_grad()
def measure_inference_time(
    model: nn.Module,
    device: torch.device,
    input_shape: Tuple[int, int, int] = (3, 224, 224),
    batch_size: int = 32,
    warmup_iters: int = 20,
    measure_iters: int = 100,
) -> Dict[str, Any]:
    """
    Benchmark single-image and batched inference latency with warm-up runs and
    explicit CUDA synchronization when running on GPU.
    """
    model = model.to(device)
    model.eval()

    def _benchmark_bs(bs: int, n_warmup: int, n_iters: int) -> Dict[str, float]:
        dummy_input = torch.randn((bs, *input_shape), device=device)

        for _ in range(n_warmup):
            _ = model(dummy_input)
        if device.type == "cuda":
            torch.cuda.synchronize(device)

        latencies_ms: List[float] = []
        for _ in range(n_iters):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            _ = model(dummy_input)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        arr = np.array(latencies_ms, dtype=np.float64)
        mean_ms = float(arr.mean())
        return {
            "batch_size": int(bs),
            "mean_batch_ms": round(mean_ms, 4),
            "median_batch_ms": round(float(np.median(arr)), 4),
            "std_batch_ms": round(float(arr.std()), 4),
            "p95_batch_ms": round(float(np.percentile(arr, 95)), 4),
            "ms_per_image": round(mean_ms / bs, 4),
            "throughput_images_per_sec": round((bs * 1000.0) / max(mean_ms, 1e-9), 2),
        }

    single_stats = _benchmark_bs(1, warmup_iters, measure_iters)
    batch_stats = _benchmark_bs(batch_size, warmup_iters, measure_iters)

    return {
        "device": str(device),
        "cuda_synchronized": device.type == "cuda",
        "warmup_iters": int(warmup_iters),
        "measure_iters": int(measure_iters),
        "input_shape": list(input_shape),
        "single_image": single_stats,
        "batch": batch_stats,
    }


def plot_training_curves(
    history: Dict[str, List[float]],
    title_prefix: str = "Custom CNN",
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """Plot side-by-side Training/Validation Loss and Accuracy curves."""
    epochs = history["epoch"]
    best_idx = int(np.argmax(history["val_acc"]))
    best_epoch = epochs[best_idx]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    # Loss subplot
    axes[0].plot(epochs, history["train_loss"], marker="o", markersize=4, label="Train Loss")
    axes[0].plot(epochs, history["val_loss"], marker="s", markersize=4, label="Validation Loss")
    axes[0].axvline(best_epoch, color="gray", linestyle="--", linewidth=1.1, label=f"Best Epoch ({best_epoch})")
    axes[0].set_title(f"{title_prefix} — Training vs. Validation Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.35)

    # Accuracy subplot
    train_acc_pct = [a * 100.0 for a in history["train_acc"]]
    val_acc_pct = [a * 100.0 for a in history["val_acc"]]
    axes[1].plot(epochs, train_acc_pct, marker="o", markersize=4, label="Train Accuracy")
    axes[1].plot(epochs, val_acc_pct, marker="s", markersize=4, label="Validation Accuracy")
    axes[1].axvline(best_epoch, color="gray", linestyle="--", linewidth=1.1, label=f"Best Epoch ({best_epoch})")
    axes[1].set_title(f"{title_prefix} — Training vs. Validation Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].legend()
    axes[1].grid(True, alpha=0.35)

    plt.tight_layout()
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_confusion_matrix(
    cm: np.ndarray,
    class_ids: List[int],
    title: str = "Confusion Matrix (Row-Normalized)",
    save_path: Optional[Path] = None,
    normalize: bool = True,
) -> plt.Figure:
    """Plot a readable 43x43 confusion matrix heatmap."""
    if normalize:
        row_sums = cm.sum(axis=1, keepdims=True)
        matrix = np.divide(cm.astype(np.float64), np.maximum(row_sums, 1))
        cbar_label = "Recall Proportion (Row-Normalized)"
        vmax = 1.0
    else:
        matrix = cm
        cbar_label = "Sample Count"
        vmax = None

    fig, ax = plt.subplots(figsize=(14, 12))
    sns.heatmap(
        matrix,
        cmap="Blues",
        vmin=0.0,
        vmax=vmax,
        xticklabels=class_ids,
        yticklabels=class_ids,
        square=True,
        cbar_kws={"label": cbar_label, "shrink": 0.8},
        ax=ax,
    )
    ax.set_title(title, fontsize=13, pad=12)
    ax.set_xlabel("Predicted Class ID", fontsize=11)
    ax.set_ylabel("True Class ID", fontsize=11)
    ax.tick_params(axis="both", labelsize=7.5)

    plt.tight_layout()
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig
