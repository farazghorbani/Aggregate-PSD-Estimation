import os
import random
import numpy as np
import torch
from pathlib import Path

from src.dataset import get_dataloaders
from src.model import AggregatePSDResNet50
from main import run_inference_on_sample, DEFAULT_SIEVE_SIZES

def main():
    # Set seed for reproducible picking of the 3 validation samples
    pick_seed = 2026
    rng = random.Random(pick_seed)

    # 1. Get exact validation split (seed=42)
    print("Loading dataset with seed=42 to retrieve the exact validation split...")
    _, _, _, val_dataset = get_dataloaders(
        img_dir="data/img",
        ref_dir="data/ref",
        val_ratio=0.20,
        seed=42
    )

    print(f"Total validation samples: {len(val_dataset.samples)}")

    # 2. Randomly select 3 samples exclusively from validation split
    selected_indices = rng.sample(range(len(val_dataset.samples)), 3)
    selected_samples = [val_dataset.samples[idx] for idx in selected_indices]

    # 3. Load model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    _, sample_psd, _ = val_dataset[0]
    num_bins = sample_psd.numel()
    model = AggregatePSDResNet50(num_bins=num_bins, pretrained=False)
    
    checkpoint_path = Path("outputs/best_model.pth")
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found at {checkpoint_path}")
    
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    print(f"Loaded best checkpoint from {checkpoint_path}")

    # 4. Run inference and save plots
    results = []
    output_dir = Path("outputs")
    output_dir.mkdir(parents=True, exist_ok=True)

    sieve_sizes = DEFAULT_SIEVE_SIZES[:num_bins]

    for i, (img_path, ref_path) in enumerate(selected_samples, start=1):
        filename = Path(img_path).name
        stem = Path(img_path).stem
        save_plot_name = f"val_inference_{i}_{stem}.png"
        save_plot_path = output_dir / save_plot_name

        print(f"\n[{i}/3] Evaluating: {filename}")
        res = run_inference_on_sample(
            model=model,
            img_path=img_path,
            ref_path=ref_path,
            sieve_sizes=sieve_sizes,
            device=device,
            save_path=str(save_plot_path)
        )
        res["filename"] = filename
        res["save_plot_path"] = str(save_plot_path)
        results.append(res)

    print("\n" + "=" * 80)
    print("SUMMARY OF 3 VALIDATION SAMPLES:")
    print("=" * 80)
    for i, res in enumerate(results, start=1):
        print(f"\nImage {i}: {res['filename']}")
        print(f"  Plot: {res['save_plot_path']}")
        print(f"  Alpha (Uncertainty): {res['alpha']:.4f}")
        print(f"  Hellinger Distance:  {res['hellinger']:.4f}")
        pred_geo = res["geo_metrics"]
        true_geo = res["geo_metrics_true"]
        print(f"  D10: Pred = {pred_geo['D10']:.2f} mm | True = {true_geo['D10']:.2f} mm")
        print(f"  D30: Pred = {pred_geo['D30']:.2f} mm | True = {true_geo['D30']:.2f} mm")
        print(f"  D60: Pred = {pred_geo['D60']:.2f} mm | True = {true_geo['D60']:.2f} mm")
        print(f"  Cu:  Pred = {pred_geo['Cu']:.2f} | True = {true_geo['Cu']:.2f}")
        print(f"  Cc:  Pred = {pred_geo['Cc']:.2f} | True = {true_geo['Cc']:.2f}")

if __name__ == "__main__":
    main()
