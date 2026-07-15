"""
index_images.py  —  Part A: Indexer
-------------------------------------
Processes all images in data/raw/ using FashionCLIP and stores their
L2-normalized embeddings in a FAISS IndexFlatIP (cosine similarity index).

Output artifacts (saved to data/index/):
  - faiss.index    : the FAISS index containing all image embeddings
  - metadata.json  : list of image filenames in the same order as index rows

Usage:
    python src/indexer/index_images.py
    python src/indexer/index_images.py --batch-size 64 --device cuda
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

# Fix: PyTorch and FAISS both ship libomp on macOS, causing a dual-init crash.
# Must be set before any torch/faiss imports.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import faiss
faiss.omp_set_num_threads(1)   # prevent OpenMP conflict with PyTorch on macOS
import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

# ── Paths ─────────────────────────────────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = REPO_ROOT / "data" / "raw"
INDEX_DIR = REPO_ROOT / "data" / "index"
INDEX_PATH = INDEX_DIR / "faiss.index"
META_PATH = INDEX_DIR / "metadata.json"

# ── Model ─────────────────────────────────────────────────────────────────────
# FashionCLIP: CLIP ViT-B/32 fine-tuned on fashion data (~430 MB download)
FASHION_CLIP_MODEL = "patrickjohncyh/fashion-clip"

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def load_model(device: str) -> tuple[CLIPModel, CLIPProcessor]:
    """Load FashionCLIP model and processor."""
    print(f"[indexer] Loading FashionCLIP from '{FASHION_CLIP_MODEL}' ...")
    processor = CLIPProcessor.from_pretrained(FASHION_CLIP_MODEL)
    model = CLIPModel.from_pretrained(FASHION_CLIP_MODEL)
    model.eval()
    model.to(device)
    print(f"[indexer] Model loaded on {device}.")
    return model, processor


def get_image_paths(raw_dir: Path) -> list[Path]:
    """Collect all supported image files from the raw directory."""
    paths = sorted(
        p for p in raw_dir.iterdir() if p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    if not paths:
        print(
            f"[indexer] ERROR: No images found in {raw_dir}.\n"
            "Run 'python scripts/extract_dataset.py' first.",
            file=sys.stderr,
        )
        sys.exit(1)
    print(f"[indexer] Found {len(paths):,} images in {raw_dir}.")
    return paths


def embed_images(
    model: CLIPModel,
    processor: CLIPProcessor,
    image_paths: list[Path],
    batch_size: int,
    device: str,
) -> np.ndarray:
    """
    Extract L2-normalised CLIP image embeddings for all images.

    Returns
    -------
    embeddings : np.ndarray of shape (N, D), dtype float32
    """
    all_embeddings: list[np.ndarray] = []
    failed: list[str] = []
    n_batches = (len(image_paths) + batch_size - 1) // batch_size

    with torch.no_grad():
        for batch_idx in range(n_batches):
            start = batch_idx * batch_size
            batch_paths = image_paths[start : start + batch_size]
            images = []

            for p in batch_paths:
                try:
                    img = Image.open(p).convert("RGB")
                    images.append(img)
                except Exception as exc:
                    failed.append(str(p))
                    print(f"[warn] Could not open {p.name}: {exc}", file=sys.stderr)

            if not images:
                continue

            try:
                inputs = processor(images=images, return_tensors="pt", padding=True)

                # Pass pixel_values explicitly — the processor may return extra
                # keys that get_image_features doesn't accept, causing it to
                # return BaseModelOutputWithPooling instead of a tensor.
                pixel_values = inputs["pixel_values"].to(device)

                features = model.get_image_features(pixel_values=pixel_values)  # (B, D)
                # FashionCLIP wraps the output in BaseModelOutputWithPooling;
                # the actual embedding tensor is in .pooler_output.
                if not isinstance(features, torch.Tensor):
                    features = features.pooler_output
                # L2-normalise so inner product == cosine similarity
                features = features / features.norm(dim=-1, keepdim=True)
                all_embeddings.append(features.cpu().numpy().astype(np.float32))

            except Exception as exc:
                import traceback as _tb
                print(f"\n[indexer] ERROR on batch {batch_idx}: {exc}",
                      file=sys.stderr, flush=True)
                _tb.print_exc(file=sys.stderr)

            # Print progress every 10 batches
            if (batch_idx + 1) % 10 == 0 or (batch_idx + 1) == n_batches:
                done = (batch_idx + 1) * batch_size
                print(
                    f"[indexer] {batch_idx+1}/{n_batches} batches "
                    f"({min(done, len(image_paths))}/{len(image_paths)} images)",
                    flush=True,
                )

    if failed:
        print(f"[indexer] Warning: {len(failed)} images could not be processed.")

    if not all_embeddings:
        print("[indexer] ERROR: No embeddings produced. Check errors above.", file=sys.stderr)
        sys.exit(1)

    return np.vstack(all_embeddings)  # (N, D)


def build_faiss_index(embeddings: np.ndarray) -> faiss.Index:
    """
    Build a FAISS IndexFlatIP (exact inner-product search).
    After L2 normalisation, inner product == cosine similarity.
    """
    d = embeddings.shape[1]
    index = faiss.IndexFlatIP(d)
    index.add(embeddings)
    print(f"[indexer] FAISS index built: {index.ntotal:,} vectors, dim={d}.")
    return index


def main(batch_size: int = 32, device: str = "cpu") -> None:
    INDEX_DIR.mkdir(parents=True, exist_ok=True)

    # ── 1. Discover images ────────────────────────────────────────────────────
    image_paths = get_image_paths(RAW_DIR)

    # ── 2. Load model ─────────────────────────────────────────────────────────
    model, processor = load_model(device)

    # ── 3. Extract embeddings ─────────────────────────────────────────────────
    t0 = time.time()
    embeddings = embed_images(model, processor, image_paths, batch_size, device)
    elapsed = time.time() - t0
    print(
        f"[indexer] Embedded {embeddings.shape[0]:,} images in "
        f"{elapsed:.1f}s ({elapsed / len(image_paths) * 1000:.1f} ms/image)."
    )

    # ── 4. Build FAISS index ──────────────────────────────────────────────────
    faiss_index = build_faiss_index(embeddings)

    # ── 5. Save artifacts ─────────────────────────────────────────────────────
    faiss.write_index(faiss_index, str(INDEX_PATH))
    print(f"[indexer] FAISS index saved → {INDEX_PATH}")

    # Also save raw embeddings as NumPy array so the retriever can do pure-numpy
    # cosine search (avoids FAISS-PyTorch OpenMP conflict on macOS).
    embeddings_path = INDEX_DIR / "embeddings.npy"
    np.save(str(embeddings_path), embeddings)
    print(f"[indexer] Embeddings saved  → {embeddings_path}")

    metadata = {"images": [p.name for p in image_paths]}
    META_PATH.write_text(json.dumps(metadata, indent=2))
    print(f"[indexer] Metadata saved    → {META_PATH}")



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Index fashion images with FashionCLIP.")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Number of images per forward pass (default: 32).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Torch device to use (default: auto-detect cuda/cpu).",
    )
    args = parser.parse_args()
    main(batch_size=args.batch_size, device=args.device)
