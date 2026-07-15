# Multimodal Fashion & Context Retrieval

An intelligent fashion image search engine that retrieves images from a ~3,200-image Fashionpedia dataset using **natural language queries**.

The system uses a **Two-Stage Retrieve & Re-Rank** pipeline that outperforms vanilla CLIP on compositionality and fine-grained fashion attributes.

---

## Architecture

```
Query: "A red tie and a white shirt in a formal setting."
         │
         ▼
┌─────────────────────────────────────────┐
│  Stage 1 — Bi-Encoder (FashionCLIP)    │  High Recall, Scalable
│  • Embed query with FashionCLIP text   │  (milliseconds for 3,200 images)
│  • Cosine similarity via FAISS ANN     │
│  • Returns Top-50 candidates           │
└─────────────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────────┐
│  Stage 2 — Cross-Encoder (BLIP-ITM)   │  High Precision, Compositional
│  • Image + Text processed JOINTLY      │  (solves attribute binding)
│  • BLIP ITM score for each candidate   │
│  • Re-rank → Top-5 final results       │
└─────────────────────────────────────────┘
```

### Why Two Stages?

| Issue | Vanilla CLIP | This System |
|-------|-------------|-------------|
| "Red shirt + blue pants" vs "Blue shirt + red pants" | ❌ Confused | ✅ Correct |
| Speed at 1M images | ❌ Slow | ✅ Fast (FAISS) |
| Fashion-specific attributes | ❌ Generic | ✅ FashionCLIP |
| Spatial/compositional reasoning | ❌ Bag-of-words | ✅ BLIP joint attention |

---

## Project Structure

```
Glance_assignment/
├── data/
│   ├── raw/                  # Extracted images (auto-created)
│   └── index/                # FAISS index + metadata (auto-created)
├── src/
│   ├── indexer/
│   │   └── index_images.py   # Part A: embed images → FAISS index
│   └── retriever/
│       └── search.py         # Part B: query → top-k images
├── scripts/
│   └── extract_dataset.py    # Unzip dataset → data/raw/
├── dataset/
│   └── val_test2020.zip      # Raw Fashionpedia val/test images
├── requirements.txt
└── README.md
```

---

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

> **Note:** On Apple Silicon Macs, use `faiss-cpu`. For CUDA GPUs, replace with `faiss-gpu`.

### 2. Extract the dataset

```bash
# Extract all ~3,200 images
python scripts/extract_dataset.py

# Or extract a random subset of 1,000 images (faster for testing)
python scripts/extract_dataset.py --sample 1000
```

---

## Usage

### Part A — Build the Index

Processes all images in `data/raw/` and saves a FAISS index to `data/index/`.

```bash
# CPU (default)
python src/indexer/index_images.py

# With GPU
python src/indexer/index_images.py --device cuda

# Larger batch size for faster indexing on GPU
python src/indexer/index_images.py --device cuda --batch-size 128
```

Expected output:
```
[indexer] Found 3,200 images in data/raw/
[indexer] Loading FashionCLIP ...
[indexer] 10/100 batches (320/3200 images)
[indexer] 20/100 batches (640/3200 images)
...
[indexer] 100/100 batches (3200/3200 images)
[indexer] FAISS index built: 3,200 vectors, dim=512.
[indexer] FAISS index saved → data/index/faiss.index
[indexer] Embeddings saved  → data/index/embeddings.npy
[indexer] Metadata saved    → data/index/metadata.json
```

### Part B — Search

```bash
# Single query
python src/retriever/search.py "A person in a bright yellow raincoat."

# Custom top-k and candidate pool
python src/retriever/search.py "A red tie and a white shirt" --top-k 5 --candidates 100

# Run all 5 benchmark evaluation queries
python src/retriever/search.py --eval
```

---

## Evaluation Queries

The system is evaluated against 5 standard prompts:

| # | Query | Type |
|---|-------|------|
| 1 | "A person in a bright yellow raincoat." | Attribute-specific |
| 2 | "Professional business attire inside a modern office." | Contextual/Place |
| 3 | "Someone wearing a blue shirt sitting on a park bench." | Complex semantic |
| 4 | "Casual weekend outfit for a city walk." | Style inference |
| 5 | "A red tie and a white shirt in a formal setting." | Compositional |

---

## Models Used

| Model | Role | HuggingFace ID |
|-------|------|---------------|
| **FashionCLIP** | Bi-encoder (Stage 1) | `patrickjohncyh/fashion-clip` |
| **BLIP-ITM** | Cross-encoder re-ranker (Stage 2) | `Salesforce/blip-itm-base-coco` |

---

## Programmatic API

```python
import sys
sys.path.insert(0, '.')  # run from project root
from src.retriever.search import load_models, search

# Load all models once
state = load_models(device='cpu')

# Search any query
results = search("Casual weekend outfit for a city walk.", state, top_k=5)

for r in results:
    print(r["image"], f"  ITM={r['itm_score']:.4f}")
```

---

## Future Work

### Extending to Locations & Weather
- **Geolocation**: Attach GPS/EXIF metadata to images during indexing; augment FAISS with a metadata filter (e.g., `city=Tokyo`). Alternatively, use a geo-aware image encoder fine-tuned on Places365 to embed location context into the image vector.
- **Weather**: Train a lightweight weather classifier (sunny/rainy/snowy) on top of ViT features; store weather labels in metadata and filter Stage-1 candidates before re-ranking.

### Improving Precision
- **Structured attribute extraction**: Run a fashion attribute detector (e.g., DeepFashion2) on query images to extract structured slots (garment type, color, pattern) and combine with dense embeddings.
- **Ensemble re-ranking**: Combine BLIP-ITM score with a specialized color-matching signal and a texture/pattern embedding.
- **Fine-tune on user feedback**: Collect click-through data and fine-tune FashionCLIP with contrastive loss (hard negatives from retrieval misses).
- **Query expansion**: Use an LLM to expand the query with synonyms and attribute alternatives before Stage-1 retrieval.

---

## Scalability

| Scale | Approach |
|-------|----------|
| 3,200 images | `IndexFlatIP` (exact, in-memory) |
| 100K images | Switch to `IndexIVFFlat` with `nlist=256` |
| 1M+ images | `IndexIVFPQ` (compressed) + GPU FAISS or Qdrant/Weaviate |

The retrieval logic (Stage 1 + Stage 2) is **unchanged** at any scale — only the FAISS index type needs to be swapped.

---

## Compatibility Notes

- **Python 3.14 on macOS**: `tqdm` causes a semaphore crash in Python 3.14; replaced with plain `print` progress. `faiss-cpu` conflicts with PyTorch's OpenMP on Apple Silicon; Stage-1 retrieval uses pure NumPy matrix multiplication instead (`query @ embeddings.T`), which is equally fast at ≤10K images.
- **Device**: Defaults to `cpu`. Pass `--device cuda` for GPU. MPS (Apple Silicon) is intentionally skipped for BLIP-ITM compatibility.
