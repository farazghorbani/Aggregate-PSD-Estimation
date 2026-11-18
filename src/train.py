import os
from pathlib import Path

# Ensure Matplotlib config dir is inside workspace
cache_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".cache", "matplotlib"))
os.makedirs(cache_dir, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", cache_dir)

import time
from typing import Dict, List, Optional, Tuple
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .loss import UncertaintyHellingerLoss
from .model import AggregatePSDResNet50


class EarlyStopping:
    """
    Early stopping to halt training when validation loss stops improving.
    """
    def __init__(self, patience: int = 7, min_delta: float = 1e-5):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = float("inf")
        self.early_stop = False

    def __call__(self, val_loss: float) -> bool:
        if np.isnan(val_loss):
            return False
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            return True  # Improvement
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
            return False  # No improvement


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: UncertaintyHellingerLoss,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: Optional[torch.amp.GradScaler] = None,
    use_amp: bool = True
) -> Dict[str, float]:
    """Train model for one epoch with mixed precision (AMP) and gradient clipping."""
    model.train()
    running_loss = 0.0
    running_hellinger = 0.0
    running_alpha = 0.0
    total_samples = 0

    device_type = device.type if hasattr(device, "type") else str(device).split(":")[0]
    amp_enabled = use_amp and (device_type == "cuda")

    for images, psd_true, _ in tqdm(dataloader, desc="Training", leave=False):
        images = images.to(device, non_blocking=True)
        psd_true = psd_true.to(device, non_blocking=True)
        batch_size = images.size(0)

        optimizer.zero_grad(set_to_none=True)

        # Forward pass with mixed precision for convolutions/activations
        with torch.amp.autocast(device_type=device_type, enabled=amp_enabled):
            psd_pred, alpha = model(images)

        # Compute loss in FP32 outside autocast for numerical stability
        loss, metrics = criterion(psd_pred, psd_true, alpha)

        if scaler is not None and amp_enabled:
            scaler.scale(loss).backward()
            # Unscale gradients before gradient clipping
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        running_loss += metrics["loss"] * batch_size
        running_hellinger += metrics["hellinger"] * batch_size
        running_alpha += metrics["alpha"] * batch_size
        total_samples += batch_size

    epoch_metrics = {
        "loss": running_loss / max(total_samples, 1),
        "hellinger": running_hellinger / max(total_samples, 1),
        "alpha": running_alpha / max(total_samples, 1),
    }
    return epoch_metrics


def validate(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: UncertaintyHellingerLoss,
    device: torch.device,
    use_amp: bool = True
) -> Dict[str, float]:
    """Evaluate model on validation set."""
    model.eval()
    running_loss = 0.0
    running_hellinger = 0.0
    running_alpha = 0.0
    total_samples = 0

    device_type = device.type if hasattr(device, "type") else str(device).split(":")[0]
    amp_enabled = use_amp and (device_type == "cuda")

    with torch.no_grad():
        for images, psd_true, _ in tqdm(dataloader, desc="Validation", leave=False):
            images = images.to(device, non_blocking=True)
            psd_true = psd_true.to(device, non_blocking=True)
            batch_size = images.size(0)

            with torch.amp.autocast(device_type=device_type, enabled=amp_enabled):
                psd_pred, alpha = model(images)

            # Compute loss in FP32
            _, metrics = criterion(psd_pred, psd_true, alpha)

            running_loss += metrics["loss"] * batch_size
            running_hellinger += metrics["hellinger"] * batch_size
            running_alpha += metrics["alpha"] * batch_size
            total_samples += batch_size

    val_metrics = {
        "loss": running_loss / max(total_samples, 1),
        "hellinger": running_hellinger / max(total_samples, 1),
        "alpha": running_alpha / max(total_samples, 1),
    }
    return val_metrics


def plot_loss_curve(
    history: Dict[str, List[float]],
    save_path: str = "outputs/loss_curve.png"
):
    """
    Plots training and validation loss curves and saves the figure.
    """
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(history["train_loss"]) + 1)

    plt.figure(figsize=(10, 6), dpi=150)
    plt.plot(epochs, history["train_loss"], "o-", label="Train Loss (Uncertainty-Aware)", color="#1f77b4", lw=2)
    plt.plot(epochs, history["val_loss"], "s-", label="Validation Loss", color="#ff7f0e", lw=2)

    if "train_hellinger" in history and "val_hellinger" in history:
        plt.plot(epochs, history["train_hellinger"], "--", label="Train Hellinger Dist", color="#1f77b4", alpha=0.6)
        plt.plot(epochs, history["val_hellinger"], "--", label="Val Hellinger Dist", color="#ff7f0e", alpha=0.6)

    # Filter out NaNs if any when finding best epoch
    valid_val_losses = [v for v in history["val_loss"] if not np.isnan(v)]
    if valid_val_losses:
        best_idx = int(np.nanargmin(history["val_loss"]))
        best_epoch = best_idx + 1
        best_val_loss = history["val_loss"][best_idx]
        plt.scatter([best_epoch], [best_val_loss], color="red", s=100, zorder=5, label=f"Best Model (Epoch {best_epoch})")

    plt.title("Aggregate PSD Training & Validation Loss", fontsize=14, fontweight="bold")
    plt.xlabel("Epoch", fontsize=12)
    plt.ylabel("Loss", fontsize=12)
    plt.legend(frameon=True, fontsize=10)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"Loss curve saved to: {save_path}")


def train_pipeline(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = 30,
    lr: float = 1e-4,
    weight_decay: float = 1e-2,
    patience: int = 7,
    device: Optional[torch.device] = None,
    use_amp: bool = True,
    checkpoint_dir: str = "outputs",
    model_save_name: str = "best_model.pth"
) -> Tuple[nn.Module, Dict[str, List[float]]]:
    """
    Full training pipeline with AdamW, Early Stopping, Checkpointing,
    Gradient Clipping, and FP32 numerically-stable Loss computation.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = model.to(device)
    checkpoint_path = Path(checkpoint_dir) / model_save_name
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    # Trainable parameters only (layer4 + dual heads)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)
    criterion = UncertaintyHellingerLoss(eps=1e-6)
    early_stopping = EarlyStopping(patience=patience)

    device_type = device.type if hasattr(device, "type") else str(device).split(":")[0]
    amp_enabled = use_amp and (device_type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled) if amp_enabled else None

    history = {
        "train_loss": [],
        "train_hellinger": [],
        "train_alpha": [],
        "val_loss": [],
        "val_hellinger": [],
        "val_alpha": [],
    }

    print(f"Starting training on device: {device}")
    if device_type == "cuda":
        print(f"  GPU Name: {torch.cuda.get_device_name(0)}")
        print(f"  Mixed Precision (AMP): {'ENABLED' if amp_enabled else 'DISABLED'}")
        print(f"  Loss Precision: FP32 with eps=1e-6 (Stable)")
        print(f"  Gradient Clipping: max_norm=1.0")
    print(f"Total epochs: {epochs} | Batch size: {train_loader.batch_size} | LR: {lr} | Weight Decay: {weight_decay}")
    print(f"Early Stopping Patience: {patience}")
    print("-" * 75)

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        train_m = train_one_epoch(
            model=model,
            dataloader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            scaler=scaler,
            use_amp=amp_enabled
        )
        val_m = validate(
            model=model,
            dataloader=val_loader,
            criterion=criterion,
            device=device,
            use_amp=amp_enabled
        )
        elapsed = time.time() - t0

        history["train_loss"].append(train_m["loss"])
        history["train_hellinger"].append(train_m["hellinger"])
        history["train_alpha"].append(train_m["alpha"])
        history["val_loss"].append(val_m["loss"])
        history["val_hellinger"].append(val_m["hellinger"])
        history["val_alpha"].append(val_m["alpha"])

        improved = early_stopping(val_m["loss"])
        imp_flag = "*" if improved else " "

        print(
            f"Epoch [{epoch:02d}/{epochs:02d}] {imp_flag} | "
            f"Train Loss: {train_m['loss']:.4f} (Hel: {train_m['hellinger']:.4f}, a: {train_m['alpha']:.3f}) | "
            f"Val Loss: {val_m['loss']:.4f} (Hel: {val_m['hellinger']:.4f}, a: {val_m['alpha']:.3f}) | "
            f"Time: {elapsed:.1f}s"
        )

        if improved:
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": val_m["loss"],
                "val_hellinger": val_m["hellinger"],
                "val_alpha": val_m["alpha"],
                "num_bins": getattr(model, "num_bins", 6)
            }, checkpoint_path)
            print(f"  -> Best model checkpoint saved to {checkpoint_path}")

        if early_stopping.early_stop:
            print(f"Early stopping triggered after {epoch} epochs (no improvement for {patience} epochs).")
            break

    # Plot and save loss curve
    plot_loss_curve(history, str(Path(checkpoint_dir) / "loss_curve.png"))

    # Load best weights before returning
    if checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        print(f"Loaded best checkpoint from epoch {checkpoint['epoch']} with Val Loss {checkpoint['val_loss']:.4f}")

    return model, history
