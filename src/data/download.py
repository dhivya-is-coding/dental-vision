"""Download the Dental OPG Xray Dataset from Kaggle."""

import os
import subprocess
import sys
from pathlib import Path

DATASET_ID = "imtkaggleteam/dental-opg-xray-dataset"
RAW_DIR = Path("data/raw")


def download_dataset():
    """Download and extract the dataset using Kaggle API."""
    if any(RAW_DIR.iterdir()) if RAW_DIR.exists() else False:
        print(f"Dataset already exists at {RAW_DIR}/, skipping download.")
        print_tree(RAW_DIR, max_depth=2)
        return

    RAW_DIR.mkdir(parents=True, exist_ok=True)

    try:
        subprocess.run(["kaggle", "--version"], capture_output=True, check=True)
    except (FileNotFoundError, subprocess.CalledProcessError):
        print("ERROR: Kaggle CLI not found. Install with: pip install kaggle")
        print("Then configure API token: https://www.kaggle.com/settings -> API -> Create New Token")
        print(f"\nManual download: https://www.kaggle.com/datasets/{DATASET_ID}")
        print(f"Extract to: {RAW_DIR}/")
        sys.exit(1)

    print(f"Downloading {DATASET_ID}...")
    result = subprocess.run(
        ["kaggle", "datasets", "download", "-d", DATASET_ID, "-p", str(RAW_DIR), "--unzip"],
        capture_output=True,
        text=True,
    )

    if result.returncode != 0:
        print(f"Download failed: {result.stderr}")
        print(f"\nManual download: https://www.kaggle.com/datasets/{DATASET_ID}")
        sys.exit(1)

    print("Download complete!")
    print_tree(RAW_DIR, max_depth=2)


def print_tree(path: Path, prefix: str = "", max_depth: int = 3, _depth: int = 0):
    """Print directory tree structure."""
    if _depth >= max_depth:
        return

    entries = sorted(path.iterdir())
    dirs = [e for e in entries if e.is_dir()]
    files = [e for e in entries if e.is_file()]

    for f in files[:5]:
        print(f"{prefix}{f.name}")
    if len(files) > 5:
        print(f"{prefix}... ({len(files)} files total)")

    for i, d in enumerate(dirs):
        is_last = i == len(dirs) - 1
        print(f"{prefix}{'└── ' if is_last else '├── '}{d.name}/")
        next_prefix = prefix + ("    " if is_last else "│   ")
        print_tree(d, next_prefix, max_depth, _depth + 1)


if __name__ == "__main__":
    download_dataset()
