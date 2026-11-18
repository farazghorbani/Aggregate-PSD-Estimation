import os
from pathlib import Path
from typing import Tuple, List, Optional
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms
from PIL import Image
from sklearn.model_selection import train_test_split


class AggregatePSDDataset(Dataset):
    """
    Dataset for Aggregate Particle Size Distribution (PSD) estimation.
    Loads RGB aggregate images and corresponding ground-truth sieve fractions.
    """
    def __init__(
        self,
        samples: List[Tuple[str, str]],
        transform: Optional[transforms.Compose] = None
    ):
        """
        Args:
            samples: List of (image_path, ref_path) tuples.
            transform: Optional torchvision transform to apply to images.
        """
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, str]:
        img_path, ref_path = self.samples[idx]

        # Load RGB image
        img = Image.open(img_path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)

        # Load ground-truth sieve fractions (PSD)
        with open(ref_path, "r", encoding="utf-8") as f:
            lines = [line.strip() for line in f if line.strip()]
            psd = np.array([float(x) for x in lines], dtype=np.float32)

        # Normalize in case of tiny floating precision differences to sum to 1.0
        psd_sum = psd.sum()
        if psd_sum > 0:
            psd = psd / psd_sum

        psd_tensor = torch.from_numpy(psd)
        sample_name = Path(img_path).stem

        return img, psd_tensor, sample_name


def get_transforms() -> Tuple[transforms.Compose, transforms.Compose]:
    """
    Returns train and validation transforms.
    
    Scale-invariant augmentations ONLY applied to train:
    - Resize 512x512
    - RandomHorizontalFlip
    - RandomVerticalFlip
    - Slight ColorJitter (brightness, contrast, saturation)
    - STRICTLY NO cropping or zooming to preserve physical aggregate scale.
    """
    imagenet_mean = [0.485, 0.456, 0.406]
    imagenet_std = [0.229, 0.224, 0.225]

    train_transform = transforms.Compose([
        transforms.Resize((512, 512)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
    ])

    val_transform = transforms.Compose([
        transforms.Resize((512, 512)),
        transforms.ToTensor(),
        transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
    ])

    return train_transform, val_transform


def find_matched_samples(
    img_dir: str = "data/img",
    ref_dir: str = "data/ref"
) -> List[Tuple[str, str]]:
    """
    Finds matching image and reference pairs based on stem name.
    """
    img_path = Path(img_dir)
    ref_path = Path(ref_dir)

    # In case path casing differs (e.g. data/Img vs data/img)
    if not img_path.exists():
        alt_img = img_path.parent / "Img"
        if alt_img.exists():
            img_path = alt_img

    if not ref_path.exists():
        alt_ref = ref_path.parent / "Ref"
        if alt_ref.exists():
            ref_path = alt_ref

    img_extensions = {".jpg", ".jpeg", ".png", ".bmp"}
    img_files = {
        p.stem: p for p in img_path.iterdir()
        if p.is_file() and p.suffix.lower() in img_extensions
    }
    ref_files = {
        p.stem: p for p in ref_path.iterdir()
        if p.is_file() and p.suffix.lower() == ".txt"
    }

    common_keys = sorted(list(set(img_files.keys()) & set(ref_files.keys())))
    if not common_keys:
        raise FileNotFoundError(
            f"No matching image and ref files found between {img_path} and {ref_path}."
        )

    matched = [(str(img_files[k]), str(ref_files[k])) for k in common_keys]
    return matched


def get_dataloaders(
    img_dir: str = "data/img",
    ref_dir: str = "data/ref",
    batch_size: int = 16,
    val_ratio: float = 0.20,
    seed: int = 42,
    num_workers: int = 0,
    max_samples: Optional[int] = None
) -> Tuple[DataLoader, DataLoader, AggregatePSDDataset, AggregatePSDDataset]:
    """
    Splits matched dataset into 80% train and 20% validation (seed=42)
    and returns DataLoaders with appropriate transforms.
    """
    samples = find_matched_samples(img_dir, ref_dir)
    if max_samples is not None and max_samples < len(samples):
        # Deterministic slice if max_samples is specified
        rng = np.random.RandomState(seed)
        indices = rng.choice(len(samples), size=max_samples, replace=False)
        samples = [samples[i] for i in sorted(indices)]

    train_samples, val_samples = train_test_split(
        samples,
        test_size=val_ratio,
        random_state=seed,
        shuffle=True
    )

    train_transform, val_transform = get_transforms()

    train_dataset = AggregatePSDDataset(train_samples, transform=train_transform)
    val_dataset = AggregatePSDDataset(val_samples, transform=val_transform)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )

    return train_loader, val_loader, train_dataset, val_dataset
