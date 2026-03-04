"""Preprocess dental X-ray images into binary classification format."""

import argparse
import shutil
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split

RAW_DIR = Path("data/raw/Dental OPG XRAY Dataset/Dental OPG (Classification)")
TRAIN_DIR = Path("data/train")
VAL_DIR = Path("data/val")
TEST_DIR = Path("data/test")

IMAGE_SIZE = (224, 224)
RANDOM_SEED = 42

# Map original class folders to binary labels
CLASS_MAPPING = {
    "Healthy Teeth": "acceptable",
    "Caries": "needs_review",
    "BDC-BDR": "needs_review",
    "Fractured Teeth": "needs_review",
    "Impacted teeth": "needs_review",
    "Infection": "needs_review",
}


def collect_images():
    """Collect all image paths with their binary labels."""
    images = []
    labels = []

    for class_dir in sorted(RAW_DIR.iterdir()):
        if not class_dir.is_dir() or class_dir.name not in CLASS_MAPPING:
            continue

        binary_label = CLASS_MAPPING[class_dir.name]
        for img_path in sorted(class_dir.iterdir()):
            if img_path.suffix.lower() in (".jpg", ".jpeg", ".png"):
                images.append(img_path)
                labels.append(binary_label)

    return images, labels


def split_dataset(images, labels):
    """Split into train/val/test with stratification (70/15/15)."""
    # First split: 70% train, 30% temp
    train_imgs, temp_imgs, train_labels, temp_labels = train_test_split(
        images, labels, test_size=0.30, stratify=labels, random_state=RANDOM_SEED
    )

    # Second split: 50/50 of temp -> 15% val, 15% test
    val_imgs, test_imgs, val_labels, test_labels = train_test_split(
        temp_imgs, temp_labels, test_size=0.50, stratify=temp_labels, random_state=RANDOM_SEED
    )

    return (
        (train_imgs, train_labels),
        (val_imgs, val_labels),
        (test_imgs, test_labels),
    )


def copy_and_resize(images, labels, dest_dir):
    """Copy images to destination, resizing to 224x224."""
    counts = {"acceptable": 0, "needs_review": 0}

    for img_path, label in zip(images, labels):
        label_dir = dest_dir / label
        label_dir.mkdir(parents=True, exist_ok=True)

        # Use unique name: originalclass_filename
        dest_path = label_dir / f"{img_path.parent.name}_{img_path.name}"

        img = Image.open(img_path).convert("RGB")
        img = img.resize(IMAGE_SIZE, Image.LANCZOS)
        img.save(dest_path, quality=95)

        counts[label] += 1

    return counts


def preprocess(force=False):
    """Run full preprocessing pipeline."""
    if TRAIN_DIR.exists() and any(TRAIN_DIR.iterdir()) and not force:
        print("Processed data already exists. Use --force to reprocess.")
        print_summary()
        return

    if not RAW_DIR.exists():
        print(f"ERROR: Raw data not found at {RAW_DIR}")
        print("Run `python src/data/download.py` first.")
        return

    # Clean existing processed data
    for d in [TRAIN_DIR, VAL_DIR, TEST_DIR]:
        if d.exists():
            shutil.rmtree(d)

    print("Collecting images...")
    images, labels = collect_images()
    print(f"Found {len(images)} images ({labels.count('acceptable')} acceptable, {labels.count('needs_review')} needs_review)")

    print("Splitting dataset (70/15/15)...")
    train_data, val_data, test_data = split_dataset(images, labels)

    print("Processing train set...")
    train_counts = copy_and_resize(*train_data, TRAIN_DIR)
    print(f"  Train: {train_counts}")

    print("Processing validation set...")
    val_counts = copy_and_resize(*val_data, VAL_DIR)
    print(f"  Val: {val_counts}")

    print("Processing test set...")
    test_counts = copy_and_resize(*test_data, TEST_DIR)
    print(f"  Test: {test_counts}")

    print("\nPreprocessing complete!")
    print_summary()


def print_summary():
    """Print dataset split summary."""
    print("\n=== Dataset Summary ===")
    for split_name, split_dir in [("Train", TRAIN_DIR), ("Val", VAL_DIR), ("Test", TEST_DIR)]:
        if not split_dir.exists():
            continue
        acceptable = len(list((split_dir / "acceptable").glob("*"))) if (split_dir / "acceptable").exists() else 0
        needs_review = len(list((split_dir / "needs_review").glob("*"))) if (split_dir / "needs_review").exists() else 0
        total = acceptable + needs_review
        print(f"  {split_name:5s}: {total:3d} images (acceptable: {acceptable}, needs_review: {needs_review})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocess dental X-ray dataset")
    parser.add_argument("--force", action="store_true", help="Force reprocessing even if data exists")
    args = parser.parse_args()
    preprocess(force=args.force)
