"""
data_pipeline.py
================
PyTorch Dataset, augmentation pipeline, and DataLoader factory
for the ISIC 2019 skin lesion classifier.

Used by:
  - Local smoke tests / EDA validation
  - Modal training scripts (Phases 4 & 5)

Import in your training script:
    from data_pipeline import build_loaders, CLASSES, NUM_CLASSES
"""

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms

# ---------------------------------------------------------------------------
# CONSTANTS
# ---------------------------------------------------------------------------
CLASSES    = ["MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC"]
NUM_CLASSES = len(CLASSES)
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}

# ImageNet stats — used for both EfficientNet-B4 and ViT-B/16
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


# ---------------------------------------------------------------------------
# AUGMENTATION PIPELINES
# ---------------------------------------------------------------------------
def build_train_transform(img_size: int = 380) -> transforms.Compose:
    """
    Training augmentation pipeline.

    Design rationale:
      - RandomHorizontalFlip / RandomVerticalFlip: dermoscopy images have no
        canonical orientation; both flips are safe.
      - RandomRotation(30): lesions appear at arbitrary angles.
      - ColorJitter: accounts for variation in dermoscope lighting and skin tone.
        Keep saturation/hue modest — avoid distorting the color patterns that
        are clinically meaningful (e.g. the red/white/blue-black rule in MEL).
      - RandomResizedCrop: simulates variation in lesion-to-image ratio and
        zoom level across dermoscopes. scale=(0.7, 1.0) avoids over-cropping.
      - RandomErasing (Cutout): randomly masks a patch during training, which
        discourages the model from relying on a single region and improves
        robustness to partial hair occlusion.
    """
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(degrees=30),
        transforms.ColorJitter(
            brightness=0.2,
            contrast=0.2,
            saturation=0.1,   # keep low — color is clinically relevant
            hue=0.05,         # keep very low — hue shift can mislead model
        ),
        transforms.RandomResizedCrop(
            size=img_size,
            scale=(0.7, 1.0),
            ratio=(0.9, 1.1),
        ),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        transforms.RandomErasing(
            p=0.3,
            scale=(0.02, 0.15),  # erase 2–15% of image area
            ratio=(0.3, 3.0),
            value=0,
        ),
    ])


def build_val_transform(img_size: int = 380) -> transforms.Compose:
    """
    Validation / test transform — no augmentation, deterministic.
    Slightly larger resize then center crop to match training crop behavior.
    """
    return transforms.Compose([
        transforms.Resize((int(img_size * 1.1), int(img_size * 1.1))),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


# ---------------------------------------------------------------------------
# DATASET
# ---------------------------------------------------------------------------
class ISICDataset(Dataset):
    """
    ISIC 2019 skin lesion dataset.

    Args:
        csv_path    : path to train.csv / val.csv / test.csv
        img_dir     : directory containing .jpg images
        transform   : torchvision transform pipeline
        return_path : if True, __getitem__ also returns the image path
                      (useful for GradCAM and error analysis)
    """

    def __init__(
        self,
        csv_path: str | Path,
        img_dir:  str | Path,
        transform: transforms.Compose | None = None,
        return_path: bool = False,
    ):
        self.df          = pd.read_csv(csv_path)
        self.img_dir     = Path(img_dir)
        self.transform   = transform
        self.return_path = return_path

        # Validate label column exists
        if "label" not in self.df.columns:
            raise ValueError(
                "CSV must have a 'label' column. "
                "Re-run the EDA notebook to regenerate splits."
            )

        # Map string labels to integer indices
        self.df["label_idx"] = self.df["label"].map(CLASS_TO_IDX)
        missing = self.df["label_idx"].isna().sum()
        if missing > 0:
            bad = self.df[self.df["label_idx"].isna()]["label"].unique()
            raise ValueError(f"Unknown labels in CSV: {bad}")

        self.df["label_idx"] = self.df["label_idx"].astype(int)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]

        # Load image — try common extensions
        img_path = None
        for ext in [".jpg", ".jpeg", ".png"]:
            candidate = self.img_dir / f"{row['image']}{ext}"
            if candidate.exists():
                img_path = candidate
                break

        if img_path is None:
            # Return a black image rather than crashing mid-epoch
            # (flagged in quality_audit.csv as missing)
            img = Image.fromarray(
                np.zeros((380, 380, 3), dtype=np.uint8)
            )
        else:
            img = Image.open(img_path).convert("RGB")

        if self.transform:
            img = self.transform(img)

        label = torch.tensor(row["label_idx"], dtype=torch.long)

        if self.return_path:
            return img, label, str(img_path or "missing")
        return img, label

    def class_counts(self) -> dict[str, int]:
        """Return count per class — useful for computing sampler weights."""
        return self.df["label"].value_counts().reindex(CLASSES).to_dict()


# ---------------------------------------------------------------------------
# WEIGHTED RANDOM SAMPLER
# ---------------------------------------------------------------------------
def build_sampler(train_csv: str | Path) -> WeightedRandomSampler:
    """
    Build a WeightedRandomSampler from precomputed weights.

    Tries to load train_sample_weights.npy from the same directory as
    train_csv first. Falls back to computing weights on the fly.

    Note: do NOT use shuffle=True in DataLoader when using a sampler.
    """
    weights_path = Path(train_csv).parent / "train_sample_weights.npy"

    if weights_path.exists():
        weights = np.load(weights_path).astype(np.float64)
    else:
        # Compute on the fly from class frequencies
        df = pd.read_csv(train_csv)
        counts      = df["label"].value_counts().reindex(CLASSES)
        class_w     = 1.0 / counts
        weights     = df["label"].map(class_w).values.astype(np.float64)
        weights    /= weights.sum()

    return WeightedRandomSampler(
        # Avoid torch.from_numpy — fails if PyTorch was built without NumPy linkage.
        weights=torch.tensor(weights.tolist(), dtype=torch.float64),
        num_samples=len(weights),
        replacement=True,
    )


# ---------------------------------------------------------------------------
# DATALOADER FACTORY
# ---------------------------------------------------------------------------
def build_loaders(
    splits_dir:  str | Path,
    img_dir:     str | Path,
    img_size:    int  = 380,
    batch_size:  int  = 32,
    num_workers: int  = 4,
    use_sampler: bool = True,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """
    Build train, val, and test DataLoaders.

    Args:
        splits_dir  : directory containing train.csv, val.csv, test.csv
        img_dir     : directory containing .jpg images
        img_size    : input resolution (380 for EfficientNet-B4, 224 for ViT)
        batch_size  : training batch size
        num_workers : DataLoader worker processes
        use_sampler : if True, use WeightedRandomSampler for training loader
                      to oversample minority classes

    Returns:
        (train_loader, val_loader, test_loader)

    Usage:
        train_loader, val_loader, test_loader = build_loaders(
            splits_dir="/data/splits",
            img_dir="/data/isic2019/images",
            img_size=380,
            batch_size=32,
        )
    """
    splits_dir = Path(splits_dir)
    img_dir    = Path(img_dir)

    train_ds = ISICDataset(
        csv_path  = splits_dir / "train.csv",
        img_dir   = img_dir,
        transform = build_train_transform(img_size),
    )
    val_ds = ISICDataset(
        csv_path  = splits_dir / "val.csv",
        img_dir   = img_dir,
        transform = build_val_transform(img_size),
    )
    test_ds = ISICDataset(
        csv_path    = splits_dir / "test.csv",
        img_dir     = img_dir,
        transform   = build_val_transform(img_size),
        return_path = True,   # keep paths for error analysis in Phase 6
    )

    sampler = build_sampler(splits_dir / "train.csv") if use_sampler else None

    train_loader = DataLoader(
        train_ds,
        batch_size  = batch_size,
        sampler     = sampler,
        shuffle     = (sampler is None),   # mutually exclusive with sampler
        num_workers = num_workers,
        pin_memory  = True,
        drop_last   = True,   # avoids tiny final batch affecting BatchNorm
    )
    val_loader = DataLoader(
        val_ds,
        batch_size  = batch_size * 2,      # no gradients, can double batch size
        shuffle     = False,
        num_workers = num_workers,
        pin_memory  = True,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size  = batch_size * 2,
        shuffle     = False,
        num_workers = num_workers,
        pin_memory  = True,
    )

    return train_loader, val_loader, test_loader


# ---------------------------------------------------------------------------
# QUICK SANITY CHECK
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--splits-dir", default="./data/splits",
                        help="Path to directory with train/val/test CSVs")
    parser.add_argument("--img-dir",    default="./data/isic2019_images",
                        help="Path to ISIC 2019 image directory")
    parser.add_argument("--img-size",   type=int, default=380)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    print("Building DataLoaders...")
    train_loader, val_loader, test_loader = build_loaders(
        splits_dir  = args.splits_dir,
        img_dir     = args.img_dir,
        img_size    = args.img_size,
        batch_size  = args.batch_size,
        num_workers = 0,   # 0 for local debugging
    )

    print(f"\nDataset sizes:")
    print(f"  Train : {len(train_loader.dataset):>6,} images | "
          f"{len(train_loader):>4} batches of {args.batch_size}")
    print(f"  Val   : {len(val_loader.dataset):>6,} images | "
          f"{len(val_loader):>4} batches")
    print(f"  Test  : {len(test_loader.dataset):>6,} images | "
          f"{len(test_loader):>4} batches")

    print("\nLoading one training batch...")
    imgs, labels = next(iter(train_loader))
    print(f"  Image tensor : {imgs.shape}   dtype={imgs.dtype}")
    print(f"  Label tensor : {labels.shape}  dtype={labels.dtype}")
    print(f"  Pixel range  : [{imgs.min():.2f}, {imgs.max():.2f}]")

    counts = {CLASSES[i]: (labels == i).sum().item() for i in range(NUM_CLASSES)}
    print(f"\n  Class distribution in this batch (sampler active):")
    for cls, n in counts.items():
        bar = "#" * n
        print(f"    {cls:4s}: {n:2d}  {bar}")

    print("\nSanity check passed.")