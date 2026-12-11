"""
Reusable PyTorch training, validation, scheduling, early stopping, and
checkpoint management engine for GTSRB traffic sign classification.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader


@dataclass
class TrainingConfig:
    """Configurable hyperparameters for model training runs."""

    model_name: str = "custom_cnn"
    epochs: int = 20
    batch_size: int = 32
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    optimizer_name: str = "adamw"
    momentum: float = 0.9
    scheduler_name: str = "cosine"
    min_lr: float = 1e-6
    lr_plateau_factor: float = 0.5
    lr_plateau_patience: int = 3
    early_stopping_patience: Optional[int] = 7
    grad_clip_norm: Optional[float] = 1.0
    use_amp: bool = True
    seed: int = 42

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def create_optimizer(model: nn.Module, config: TrainingConfig) -> torch.optim.Optimizer:
    """Create an optimizer over all trainable (requires_grad=True) parameters."""
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise ValueError("Model has no trainable parameters (requires_grad=True).")

    opt_name = config.optimizer_name.lower().strip()
    if opt_name == "adamw":
        return torch.optim.AdamW(
            params,
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
    if opt_name == "adam":
        return torch.optim.Adam(
            params,
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
    if opt_name == "sgd":
        return torch.optim.SGD(
            params,
            lr=config.learning_rate,
            momentum=config.momentum,
            weight_decay=config.weight_decay,
            nesterov=True,
        )
    raise ValueError(f"Unsupported optimizer '{config.optimizer_name}'. Use 'adamw', 'adam', or 'sgd'.")


def create_scheduler(
    optimizer: torch.optim.Optimizer,
    config: TrainingConfig,
) -> Optional[Any]:
    """Create a learning-rate scheduler based on TrainingConfig."""
    sched_name = config.scheduler_name.lower().strip()
    if sched_name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, config.epochs),
            eta_min=config.min_lr,
        )
    if sched_name == "reduce_on_plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=config.lr_plateau_factor,
            patience=config.lr_plateau_patience,
            min_lr=config.min_lr,
        )
    if sched_name in ("none", ""):
        return None
    raise ValueError(
        f"Unsupported scheduler '{config.scheduler_name}'. Use 'cosine', 'reduce_on_plateau', or 'none'."
    )


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: Optional[torch.amp.GradScaler] = None,
    grad_clip_norm: Optional[float] = None,
) -> Tuple[float, float]:
    """Execute one training epoch and return (average_loss, accuracy)."""
    model.train()
    use_amp = scaler is not None and device.type == "cuda"

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, labels)

        if use_amp:
            scaler.scale(loss).backward()
            if grad_clip_norm is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if grad_clip_norm is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_norm)
            optimizer.step()

        batch_size = labels.size(0)
        running_loss += float(loss.item()) * batch_size
        preds = logits.argmax(dim=1)
        correct += int((preds == labels).sum().item())
        total += batch_size

    avg_loss = running_loss / max(total, 1)
    accuracy = correct / max(total, 1)
    return avg_loss, accuracy


@torch.no_grad()
def validate_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool = False,
) -> Tuple[float, float]:
    """Evaluate one validation epoch without gradient tracking."""
    model.eval()
    amp_enabled = bool(use_amp and device.type == "cuda")

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
            logits = model(images)
            loss = criterion(logits, labels)

        batch_size = labels.size(0)
        running_loss += float(loss.item()) * batch_size
        preds = logits.argmax(dim=1)
        correct += int((preds == labels).sum().item())
        total += batch_size

    avg_loss = running_loss / max(total, 1)
    accuracy = correct / max(total, 1)
    return avg_loss, accuracy


def fit(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    config: TrainingConfig,
    device: torch.device,
    checkpoint_dir: Path,
    model_config: Optional[Dict[str, Any]] = None,
    normalization_config: Optional[Dict[str, Any]] = None,
    class_mapping: Optional[Dict[str, Any]] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Train a PyTorch model using CrossEntropyLoss, log epoch-level history,
    apply learning-rate scheduling and optional early stopping, and save the
    best checkpoint selected strictly on validation performance.
    """
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_checkpoint_path = checkpoint_dir / "best_model.pt"
    history_path = checkpoint_dir / "training_history.json"

    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = create_optimizer(model, config)
    scheduler = create_scheduler(optimizer, config)

    amp_active = bool(config.use_amp and device.type == "cuda")
    scaler = torch.amp.GradScaler(device="cuda", enabled=amp_active) if amp_active else None

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    history: Dict[str, List[float]] = {
        "epoch": [],
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "lr": [],
        "epoch_time_sec": [],
    }

    best_val_acc = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    stopped_early = False

    resolved_model_cfg = (
        model_config
        if model_config is not None
        else (model.get_config() if hasattr(model, "get_config") else {"architecture": model.__class__.__name__})
    )

    total_start = time.perf_counter()

    for epoch in range(1, config.epochs + 1):
        epoch_start = time.perf_counter()
        current_lr = float(optimizer.param_groups[0]["lr"])

        train_loss, train_acc = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            scaler=scaler,
            grad_clip_norm=config.grad_clip_norm,
        )
        val_loss, val_acc = validate_one_epoch(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            use_amp=amp_active,
        )

        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_loss)
            else:
                scheduler.step()

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        epoch_duration = time.perf_counter() - epoch_start

        history["epoch"].append(epoch)
        history["train_loss"].append(round(train_loss, 6))
        history["train_acc"].append(round(train_acc, 6))
        history["val_loss"].append(round(val_loss, 6))
        history["val_acc"].append(round(val_acc, 6))
        history["lr"].append(current_lr)
        history["epoch_time_sec"].append(round(epoch_duration, 3))

        # Select best checkpoint by highest validation accuracy (ties broken by lower val loss)
        improved = (val_acc > best_val_acc) or (
            abs(val_acc - best_val_acc) < 1e-12 and val_loss < best_val_loss
        )
        marker = ""
        if improved:
            best_val_acc = val_acc
            best_val_loss = val_loss
            best_epoch = epoch
            epochs_without_improvement = 0
            marker = " *best*"

            checkpoint_payload = {
                "epoch": epoch,
                "best_val_acc": float(best_val_acc),
                "best_val_loss": float(best_val_loss),
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
                "model_config": resolved_model_cfg,
                "training_config": config.to_dict(),
                "normalization": normalization_config,
                "class_mapping": class_mapping,
                "history": history,
            }
            torch.save(checkpoint_payload, best_checkpoint_path)
        else:
            epochs_without_improvement += 1

        if verbose:
            print(
                f"Epoch {epoch:02d}/{config.epochs:02d} | "
                f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc * 100:6.2f}% | "
                f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc * 100:6.2f}% | "
                f"LR: {current_lr:.2e} | Time: {epoch_duration:5.1f}s{marker}"
            )

        if (
            config.early_stopping_patience is not None
            and epochs_without_improvement >= config.early_stopping_patience
        ):
            stopped_early = True
            if verbose:
                print(
                    f"Early stopping triggered at epoch {epoch} "
                    f"(no validation accuracy improvement for {config.early_stopping_patience} epochs)."
                )
            break

    total_duration = time.perf_counter() - total_start

    # Save standalone training history JSON alongside checkpoint
    with history_path.open("w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    gpu_stats: Optional[Dict[str, Any]] = None
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        gpu_stats = {
            "gpu_name": props.name,
            "total_vram_mb": round(props.total_memory / (1024 ** 2), 2),
            "peak_memory_allocated_mb": round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2),
            "peak_memory_reserved_mb": round(torch.cuda.max_memory_reserved(device) / (1024 ** 2), 2),
            "amp_enabled": amp_active,
        }

    return {
        "model_name": config.model_name,
        "epochs_completed": len(history["epoch"]),
        "stopped_early": stopped_early,
        "best_epoch": int(best_epoch),
        "best_val_acc": round(float(best_val_acc), 6),
        "best_val_loss": round(float(best_val_loss), 6),
        "total_training_time_sec": round(float(total_duration), 2),
        "avg_epoch_time_sec": round(float(total_duration / max(len(history["epoch"]), 1)), 2),
        "best_checkpoint_path": str(best_checkpoint_path),
        "history_path": str(history_path),
        "gpu_stats": gpu_stats,
        "training_config": config.to_dict(),
        "history": history,
    }


def load_checkpoint(
    checkpoint_path: Path,
    model: nn.Module,
    device: torch.device,
) -> Dict[str, Any]:
    """Load saved weights into `model` and return the checkpoint metadata dictionary."""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    return checkpoint
