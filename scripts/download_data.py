"""
Script to download PhysioNet Sepsis Challenge 2019 data.

This is a public dataset specifically designed for sepsis prediction research.
Smaller and more accessible than full MIMIC-III while still being clinically relevant.

Usage:
    python scripts/download_data.py
"""

import os
import requests
import zipfile
from pathlib import Path
from tqdm import tqdm

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

# PhysioNet Challenge 2019 data URLs
TRAINING_A_URL = "https://archive.physionet.org/users/shared/challenge-2019/training_setA.zip"
TRAINING_B_URL = "https://archive.physionet.org/users/shared/challenge-2019/training_setB.zip"

def download_file(url, destination):
    """Download file with progress bar."""
    response = requests.get(url, stream=True)
    total_size = int(response.headers.get('content-length', 0))

    with open(destination, 'wb') as file, tqdm(
        desc=destination.name,
        total=total_size,
        unit='iB',
        unit_scale=True,
        unit_divisor=1024,
    ) as progress_bar:
        for data in response.iter_content(chunk_size=1024):
            size = file.write(data)
            progress_bar.update(size)

def unzip_file(zip_path, extract_to):
    """Unzip file to directory."""
    print(f"Extracting {zip_path.name}...")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_to)
    print(f"Extracted to {extract_to}")

def main():
    print("=" * 60)
    print("PhysioNet Sepsis Challenge 2019 Data Download")
    print("=" * 60)
    print()
    print("Dataset Info:")
    print("- 40,336 ICU patient records")
    print("- 40 clinical variables per hour")
    print("- Binary sepsis label (0 = no sepsis, 1 = sepsis)")
    print("- Goal: Predict sepsis 6 hours before onset")
    print()

    # Download Training Set A
    training_a_zip = RAW_DATA_DIR / "training_setA.zip"
    if not training_a_zip.exists():
        print("Downloading Training Set A (20,336 patients)...")
        download_file(TRAINING_A_URL, training_a_zip)
        unzip_file(training_a_zip, RAW_DATA_DIR / "training_setA")
    else:
        print("Training Set A already downloaded.")

    # Download Training Set B
    training_b_zip = RAW_DATA_DIR / "training_setB.zip"
    if not training_b_zip.exists():
        print("Downloading Training Set B (20,000 patients)...")
        download_file(TRAINING_B_URL, training_b_zip)
        unzip_file(training_b_zip, RAW_DATA_DIR / "training_setB")
    else:
        print("Training Set B already downloaded.")

    print()
    print("=" * 60)
    print("Download Complete!")
    print("=" * 60)
    print(f"Data location: {RAW_DATA_DIR}")
    print()
    print("Next steps:")
    print("1. Run: python scripts/explore_data.py")
    print("2. Run: python scripts/preprocess.py")
    print("3. Run: python scripts/train_baseline.py")

if __name__ == "__main__":
    main()
