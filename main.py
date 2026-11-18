import argparse
import os
from pathlib import Path

# Ensure Matplotlib and PyTorch cache dirs are inside workspace
mpl_cache = os.path.abspath(os.path.join(os.path.dirname(__file__), ".cache", "matplotlib"))
torch_cache = os.path.abspath(os.path.join(os.path.dirname(__file__), ".cache", "torch"))
os.makedirs(mpl_cache, exist_ok=True)
os.makedirs(torch_cache, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", mpl_cache)
os.environ.setdefault("TORCH_HOME", torch_cache)

from typing import Dict, List, Optional, Tuple
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter, NullFormatter
import numpy as np
import torch
from torchvision import transforms
from PIL import Image

from src.dataset import get_dataloaders, find_matched_samples, get_transforms
from src.model import AggregatePSDResNet50
from src.loss import UncertaintyHellingerLoss
from src.train import train_pipeline, plot_loss_curve

# Standard sieve sizes in mm for 2/16 mm aggregate grading
DEFAULT_SIEVE_SIZES = [2.0, 4.0, 5.6, 8.0, 11.2, 16.0]


def calculate_geotechnical_indices(
    sieve_sizes: List[float],
    cumulative_passing: np.ndarray
) -> Dict[str, float]:
    """
    Calculates D10, D30, D60, Cu, and Cc from cumulative sieve percentages.
    
    Uses standard semi-log linear interpolation:
        log10(d) vs percent passing.
    
    Formula:
        Cu = D60 / D10 (Coefficient of Uniformity)
        Cc = (D30^2) / (D60 * D10) (Coefficient of Curvature)
    """
    sieve_arr = np.array(sieve_sizes, dtype=np.float64)
    log_sizes = np.log10(sieve_arr)
    
    def interpolate_diameter(target_percent: float) -> float:
        if target_percent <= cumulative_passing[0]:
            slope = (log_sizes[1] - log_sizes[0]) / max(cumulative_passing[1] - cumulative_passing[0], 1e-6)
            log_d = log_sizes[0] - (cumulative_passing[0] - target_percent) * slope
            return float(10 ** max(log_d, np.log10(sieve_arr[0] * 0.5)))
        elif target_percent >= cumulative_passing[-1]:
            return float(sieve_arr[-1])
        else:
            log_d = np.interp(target_percent, cumulative_passing, log_sizes)
            return float(10 ** log_d)

    d10 = interpolate_diameter(10.0)
    d30 = interpolate_diameter(30.0)
    d60 = interpolate_diameter(60.0)

    # Protect against division by zero
    cu = d60 / max(d10, 1e-6)
    cc = (d30 ** 2) / max(d60 * d10, 1e-6)

    return {
        "D10": d10,
        "D30": d30,
        "D60": d60,
        "Cu": cu,
        "Cc": cc
    }


def run_inference_on_sample(
    model: torch.nn.Module,
    img_path: str,
    ref_path: Optional[str] = None,
    sieve_sizes: Optional[List[float]] = None,
    device: Optional[torch.device] = None,
    save_path: str = "outputs/inference_result.png"
) -> Dict[str, any]:
    """
    Performs inference on a single aggregate image:
    1. Plots the input image.
    2. Plots differential PSD with uncertainty parameter alpha.
    3. Plots clean semi-log cumulative grading curve (ScalarFormatter, no overlapping x-ticks).
    4. Computes D10, D30, D60, Cu, and Cc.
    """
    if sieve_sizes is None:
        sieve_sizes = DEFAULT_SIEVE_SIZES

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model.eval()
    model.to(device)

    # Load raw image
    raw_img = Image.open(img_path).convert("RGB")
    _, val_transform = get_transforms()
    img_tensor = val_transform(raw_img).unsqueeze(0).to(device)

    device_type = device.type if hasattr(device, "type") else str(device).split(":")[0]
    amp_enabled = (device_type == "cuda")

    # Inference forward pass with mixed precision
    with torch.no_grad():
        with torch.amp.autocast(device_type=device_type, enabled=amp_enabled):
            psd_pred, alpha_pred = model(img_tensor)

    pred_fractions = psd_pred.squeeze(0).cpu().numpy().astype(np.float64)
    alpha_val = alpha_pred.squeeze().item()

    # Read ground truth if provided
    true_fractions = None
    h_dist_val = None
    if ref_path and os.path.exists(ref_path):
        with open(ref_path, "r", encoding="utf-8") as f:
            true_fractions = np.array([float(x.strip()) for x in f if x.strip()], dtype=np.float64)
            if true_fractions.sum() > 0:
                true_fractions = true_fractions / true_fractions.sum()
        
        # Calculate Hellinger distance
        sqrt_p = np.sqrt(np.maximum(pred_fractions, 1e-8))
        sqrt_q = np.sqrt(np.maximum(true_fractions, 1e-8))
        h_dist_val = float((1.0 / np.sqrt(2.0)) * np.sqrt(np.sum((sqrt_p - sqrt_q) ** 2)))

    # Calculate cumulative percentages passing (0 to 100%)
    pred_cumulative = np.cumsum(pred_fractions) * 100.0
    true_cumulative = np.cumsum(true_fractions) * 100.0 if true_fractions is not None else None

    # Calculate geotechnical metrics for prediction
    geo_metrics = calculate_geotechnical_indices(sieve_sizes, pred_cumulative)
    geo_metrics_true = calculate_geotechnical_indices(sieve_sizes, true_cumulative) if true_cumulative is not None else None

    # Create visualization
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5), dpi=150)

    # Panel 1: Input image
    axes[0].imshow(raw_img)
    axes[0].set_title(f"Input Aggregate Image\n({Path(img_path).name})", fontsize=12, fontweight="bold")
    axes[0].axis("off")

    # Panel 2: Differential PSD with Alpha Uncertainty
    num_bins = len(sieve_sizes)
    x_indices = np.arange(num_bins)
    bar_width = 0.35

    if true_fractions is not None:
        axes[1].bar(x_indices - bar_width/2, true_fractions, width=bar_width, label="Ground Truth", color="#2ca02c", alpha=0.85)
        axes[1].bar(x_indices + bar_width/2, pred_fractions, width=bar_width, label="Predicted", color="#1f77b4", alpha=0.85)
    else:
        axes[1].bar(x_indices, pred_fractions, width=bar_width*1.5, label="Predicted", color="#1f77b4", alpha=0.85)

    axes[1].set_xticks(x_indices)
    axes[1].set_xticklabels([f"Bin {i+1}\n(≤{sieve_sizes[i]:g}mm)" for i in range(num_bins)], fontsize=9)
    axes[1].set_ylabel("Mass Fraction", fontsize=11)
    axes[1].set_ylim(0, max(pred_fractions.max(), (true_fractions.max() if true_fractions is not None else 0)) * 1.25)
    
    title_str = f"Differential PSD | Uncertainty α = {alpha_val:.4f}"
    if h_dist_val is not None:
        title_str += f"\nHellinger Dist = {h_dist_val:.4f}"
    axes[1].set_title(title_str, fontsize=12, fontweight="bold")
    axes[1].legend(loc="upper right", frameon=True)
    axes[1].grid(axis="y", linestyle="--", alpha=0.5)

    # Panel 3: Semi-Log Cumulative Grading Curve
    ax_log = axes[2]
    ax_log.set_xscale("log")
    
    # Clean semi-log formatting without overlapping x-ticks
    ax_log.xaxis.set_major_formatter(ScalarFormatter())
    ax_log.xaxis.set_minor_formatter(NullFormatter())
    ax_log.set_xticks(sieve_sizes)
    ax_log.set_xticklabels([f"{s:g}" for s in sieve_sizes], fontsize=10)

    # Plot curves
    if true_cumulative is not None:
        ax_log.plot(sieve_sizes, true_cumulative, "o--", color="#2ca02c", lw=2, markersize=6, label="Ground Truth Curve")
    ax_log.plot(sieve_sizes, pred_cumulative, "s-", color="#1f77b4", lw=2.2, markersize=6, label="Predicted Curve")

    # Mark D10, D30, D60 reference lines
    for p_val, col in zip([10, 30, 60], ["#9467bd", "#8c564b", "#e377c2"]):
        ax_log.axhline(p_val, color=col, linestyle=":", alpha=0.6, lw=1.2)

    ax_log.set_ylim(0, 105)
    ax_log.set_xlim(min(sieve_sizes) * 0.85, max(sieve_sizes) * 1.15)
    ax_log.set_xlabel("Sieve Size (mm) [Log Scale]", fontsize=11)
    ax_log.set_ylabel("Cumulative Passing (%)", fontsize=11)
    ax_log.set_title("Semi-Log Cumulative Grading Curve", fontsize=12, fontweight="bold")
    ax_log.grid(True, which="both", linestyle="--", alpha=0.5)

    # Annotate D-values and coefficients in text box
    metrics_text = (
        f"Pred Metrics:\n"
        f"D10 = {geo_metrics['D10']:.2f} mm\n"
        f"D30 = {geo_metrics['D30']:.2f} mm\n"
        f"D60 = {geo_metrics['D60']:.2f} mm\n"
        f"Cu  = {geo_metrics['Cu']:.2f}\n"
        f"Cc  = {geo_metrics['Cc']:.2f}"
    )
    if geo_metrics_true is not None:
        metrics_text += (
            f"\n\nTrue Metrics:\n"
            f"D10 = {geo_metrics_true['D10']:.2f} mm\n"
            f"D30 = {geo_metrics_true['D30']:.2f} mm\n"
            f"D60 = {geo_metrics_true['D60']:.2f} mm\n"
            f"Cu  = {geo_metrics_true['Cu']:.2f}\n"
            f"Cc  = {geo_metrics_true['Cc']:.2f}"
        )

    ax_log.text(
        0.04, 0.96, metrics_text,
        transform=ax_log.transAxes,
        fontsize=8.5,
        verticalalignment="top",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="white", edgecolor="#cccccc", alpha=0.9)
    )
    ax_log.legend(loc="lower right", frameon=True, fontsize=9)

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

    print(f"\n--- Inference Result Saved to: {save_path} ---")
    print(f"Sample: {Path(img_path).name}")
    print(f"Predicted Uncertainty alpha: {alpha_val:.4f}")
    if h_dist_val is not None:
        print(f"Hellinger Distance:        {h_dist_val:.4f}")
    print("\nGeotechnical Parameters (Predicted vs Ground Truth):")
    print(f"  D10: {geo_metrics['D10']:.2f} mm" + (f" (True: {geo_metrics_true['D10']:.2f} mm)" if geo_metrics_true else ""))
    print(f"  D30: {geo_metrics['D30']:.2f} mm" + (f" (True: {geo_metrics_true['D30']:.2f} mm)" if geo_metrics_true else ""))
    print(f"  D60: {geo_metrics['D60']:.2f} mm" + (f" (True: {geo_metrics_true['D60']:.2f} mm)" if geo_metrics_true else ""))
    print(f"  Cu:  {geo_metrics['Cu']:.2f}" + (f" (True: {geo_metrics_true['Cu']:.2f})" if geo_metrics_true else ""))
    print(f"  Cc:  {geo_metrics['Cc']:.2f}" + (f" (True: {geo_metrics_true['Cc']:.2f})" if geo_metrics_true else ""))

    return {
        "pred_psd": pred_fractions,
        "true_psd": true_fractions,
        "alpha": alpha_val,
        "hellinger": h_dist_val,
        "geo_metrics": geo_metrics,
        "geo_metrics_true": geo_metrics_true,
        "plot_path": save_path
    }


def main():
    parser = argparse.ArgumentParser(
        description="Aggregate PSD Estimation Pipeline with Uncertainty Quantification"
    )
    parser.add_argument("--mode", type=str, choices=["train", "infer", "both"], default="both",
                        help="Operating mode: train, infer, or both (default: both)")
    parser.add_argument("--img_dir", type=str, default="data/img", help="Directory containing RGB images")
    parser.add_argument("--ref_dir", type=str, default="data/ref", help="Directory containing reference PSD text files")
    parser.add_argument("--checkpoint_dir", type=str, default="outputs", help="Directory to save models and plots")
    parser.add_argument("--checkpoint_name", type=str, default="best_model.pth", help="Checkpoint file name")
    parser.add_argument("--epochs", type=int, default=30, help="Number of training epochs (default: 30)")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size (default: 16)")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate for AdamW (default: 1e-4)")
    parser.add_argument("--weight_decay", type=float, default=1e-2, help="Weight decay for AdamW (default: 1e-2)")
    parser.add_argument("--patience", type=int, default=7, help="Early stopping patience (default: 7)")
    parser.add_argument("--num_workers", type=int, default=0, help="Number of DataLoader workers (default: 0)")
    parser.add_argument("--no_amp", action="store_true", help="Disable mixed precision training")
    parser.add_argument("--max_samples", type=int, default=None,
                        help="Optional maximum number of samples to use (useful for fast verification)")
    parser.add_argument("--infer_sample", type=str, default=None,
                        help="Specific image path for inference (default: first validation sample)")

    args = parser.parse_args()

    # Automatically use CUDA if available
    if torch.cuda.is_available():
        device = torch.device("cuda")
        torch.backends.cudnn.benchmark = True
        device_name = torch.cuda.get_device_name(0)
        vram_mb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 2)
        print(f"Active Device: {device} ({device_name})")
        print(f"Total VRAM:    {vram_mb:.0f} MB")
        use_amp = not args.no_amp
        print(f"Mixed Precision (AMP): {'ENABLED (torch.amp.autocast(\"cuda\"))' if use_amp else 'DISABLED'}")
    else:
        device = torch.device("cpu")
        use_amp = False
        print(f"Active Device: {device}")
        print("CUDA is NOT available. Running on CPU.")

    Path(args.checkpoint_dir).mkdir(parents=True, exist_ok=True)
    checkpoint_path = Path(args.checkpoint_dir) / args.checkpoint_name

    # Load dataloaders
    train_loader, val_loader, train_dataset, val_dataset = get_dataloaders(
        img_dir=args.img_dir,
        ref_dir=args.ref_dir,
        batch_size=args.batch_size,
        val_ratio=0.20,
        seed=42,
        num_workers=args.num_workers,
        max_samples=args.max_samples
    )

    print(f"\nDataset Loaded:")
    print(f"  Total matched samples: {len(train_dataset) + len(val_dataset)}")
    print(f"  Train samples:         {len(train_dataset)} ({len(train_loader)} batches)")
    print(f"  Val samples:           {len(val_dataset)} ({len(val_loader)} batches)")

    # Sample reference to confirm number of sieve bins
    sample_img, sample_psd, _ = val_dataset[0]
    num_bins = sample_psd.numel()
    print(f"  Detected Sieve Bins:   {num_bins}")

    # Build model
    model = AggregatePSDResNet50(num_bins=num_bins, pretrained=True)
    print("\nModel Architecture Summary:")
    model.print_trainable_status()

    # Training mode
    if args.mode in ["train", "both"]:
        print("\n" + "=" * 50)
        print("Starting Training Pipeline")
        print("=" * 50)
        model, history = train_pipeline(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=args.epochs,
            lr=args.lr,
            weight_decay=args.weight_decay,
            patience=args.patience,
            device=device,
            use_amp=use_amp,
            checkpoint_dir=args.checkpoint_dir,
            model_save_name=args.checkpoint_name
        )

    # Inference mode
    if args.mode in ["infer", "both"]:
        print("\n" + "=" * 50)
        print("Running Inference and Geotechnical Evaluation")
        print("=" * 50)
        
        # Load best checkpoint if available
        if checkpoint_path.exists():
            ckpt = torch.load(checkpoint_path, map_location=device)
            model.load_state_dict(ckpt["model_state_dict"])
            print(f"Loaded checkpoint from {checkpoint_path}")

        # Choose inference sample
        if args.infer_sample and os.path.exists(args.infer_sample):
            img_path = args.infer_sample
            ref_path = None
        else:
            img_path, ref_path = val_dataset.samples[0]

        infer_output_plot = str(Path(args.checkpoint_dir) / "inference_result.png")
        run_inference_on_sample(
            model=model,
            img_path=img_path,
            ref_path=ref_path,
            sieve_sizes=DEFAULT_SIEVE_SIZES[:num_bins],
            device=device,
            save_path=infer_output_plot
        )


if __name__ == "__main__":
    main()
