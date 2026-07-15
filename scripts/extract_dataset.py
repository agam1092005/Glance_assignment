"""
extract_dataset.py
------------------
Extracts the Fashionpedia val_test2020.zip into data/raw/.

Usage:
    python scripts/extract_dataset.py
    python scripts/extract_dataset.py --sample 1000   # random subset of N images
"""

import argparse
import os
import random
import shutil
import zipfile
from pathlib import Path

# Paths (relative to repo root)
REPO_ROOT = Path(__file__).resolve().parents[1]
ZIP_PATH = REPO_ROOT / "dataset" / "val_test2020.zip"
RAW_DIR = REPO_ROOT / "data" / "raw"


def extract(zip_path: Path, out_dir: Path, sample: int | None = None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path, "r") as zf:
        # Collect only JPG file entries (skip directory entries)
        members = [m for m in zf.infolist() if m.filename.endswith(".jpg")]
        print(f"[extract] Found {len(members):,} images in archive.")

        if sample is not None and sample < len(members):
            random.seed(42)
            members = random.sample(members, sample)
            print(f"[extract] Sampling {sample} images (seed=42).")

        for member in members:
            # Flatten: strip leading directory (e.g. "test/")
            filename = Path(member.filename).name
            dest = out_dir / filename
            if dest.exists():
                continue  # already extracted
            with zf.open(member) as src, open(dest, "wb") as dst:
                shutil.copyfileobj(src, dst)

    extracted = list(out_dir.glob("*.jpg"))
    print(f"[extract] Done. {len(extracted):,} images in {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract Fashionpedia dataset.")
    parser.add_argument(
        "--sample",
        type=int,
        default=None,
        help="If set, randomly sample N images from the archive.",
    )
    args = parser.parse_args()

    if not ZIP_PATH.exists():
        raise FileNotFoundError(f"ZIP not found: {ZIP_PATH}")

    extract(ZIP_PATH, RAW_DIR, sample=args.sample)


if __name__ == "__main__":
    main()
