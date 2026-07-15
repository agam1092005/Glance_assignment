"""
search.py  —  Part B: Retriever
---------------------------------
Two-stage fashion image retrieval:

  Stage 1 (Bi-Encoder)   : FashionCLIP text encoder + FAISS ANN → Top-50 candidates
  Stage 2 (Cross-Encoder): BLIP Image-Text Matching (ITM)       → Re-rank → Top-k

The two-stage design solves vanilla CLIP's compositionality weakness:
  - CLIP ("bag of words") can confuse "red shirt + blue pants" with
    "blue shirt + red pants" because it embeds text and image independently.
  - BLIP-ITM processes image + text *jointly*, attending to which words
    map to which spatial regions → accurate attribute binding.

Usage (CLI):
    python src/retriever/search.py "A person in a bright yellow raincoat."
    python src/retriever/search.py "A red tie and a white shirt" --top-k 5 --candidates 100
    python src/retriever/search.py --eval   # run all 5 benchmark queries

Programmatic:
    import subprocess
    subprocess.run([
        "python", "src/retriever/search.py",
        "Casual weekend outfit for a city walk.", "--top-k", "5"
    ])
"""

import argparse
import json
import os
import sys
from pathlib import Path

# Fix: PyTorch and FAISS both ship libomp on macOS, causing a dual-init crash.
# Must be set BEFORE any torch/faiss imports.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch
from PIL import Image
from transformers import (
    BlipForImageTextRetrieval,
    BlipProcessor,
    CLIPModel,
    CLIPProcessor,
)

# ── Paths ─────────────────────────────────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = REPO_ROOT / "data" / "raw"
EMBEDDINGS_PATH = REPO_ROOT / "data" / "index" / "embeddings.npy"
META_PATH = REPO_ROOT / "data" / "index" / "metadata.json"

# ── Model IDs ─────────────────────────────────────────────────────────────────
FASHION_CLIP_MODEL = "patrickjohncyh/fashion-clip"   # Bi-encoder (Stage 1)
BLIP_ITM_MODEL = "Salesforce/blip-itm-base-coco"    # Cross-encoder (Stage 2)

# ── Benchmark evaluation queries ──────────────────────────────────────────────
EVAL_QUERIES = [
    "A person in a bright yellow raincoat.",
    "Professional business attire inside a modern office.",
    "Someone wearing a blue shirt sitting on a park bench.",
    "Casual weekend outfit for a city walk.",
    "A red tie and a white shirt in a formal setting.",
]


# ── Helpers ───────────────────────────────────────────────────────────────────

def _auto_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    # NOTE: MPS (Apple Silicon) can crash with BLIP-ITM on Python 3.14;
    # use CPU for maximum compatibility.
    return "cpu"


def load_models(device: str):
    """Load embeddings, FashionCLIP, and BLIP-ITM. Returns a state dict."""
    if not EMBEDDINGS_PATH.exists():
        print(
            f"[retriever] ERROR: embeddings not found at {EMBEDDINGS_PATH}.\n"
            "Run 'python src/indexer/index_images.py' first.",
            file=sys.stderr,
        )
        sys.exit(1)

    print(f"[retriever] Device: {device}", flush=True)

    print("[retriever] Loading embeddings …", flush=True)
    embeddings = np.load(str(EMBEDDINGS_PATH))          # (N, D) float32
    image_names = json.loads(META_PATH.read_text())["images"]
    print(f"[retriever]   {embeddings.shape[0]:,} vectors, dim={embeddings.shape[1]}", flush=True)

    print("[retriever] Loading FashionCLIP …", flush=True)
    clip_processor = CLIPProcessor.from_pretrained(FASHION_CLIP_MODEL)
    clip_model = CLIPModel.from_pretrained(FASHION_CLIP_MODEL)
    clip_model.eval()
    clip_model.to(device)

    print("[retriever] Loading BLIP-ITM …", flush=True)
    blip_processor = BlipProcessor.from_pretrained(BLIP_ITM_MODEL)
    blip_model = BlipForImageTextRetrieval.from_pretrained(BLIP_ITM_MODEL)
    blip_model.eval()
    blip_model.to(device)

    print("[retriever] All models ready.", flush=True)
    return {
        "embeddings": embeddings,
        "image_names": image_names,
        "clip_processor": clip_processor,
        "clip_model": clip_model,
        "blip_processor": blip_processor,
        "blip_model": blip_model,
        "device": device,
    }


# ── Stage 1: Bi-Encoder ───────────────────────────────────────────────────────

def embed_query(query: str, state: dict) -> np.ndarray:
    """
    Encode a text query with FashionCLIP's text encoder.
    Returns L2-normalised float32 vector of shape (1, D).
    """
    proc = state["clip_processor"]
    model = state["clip_model"]
    device = state["device"]

    inputs = proc(text=[query], return_tensors="pt", padding=True, truncation=True)
    # Pass only token IDs and attention mask — extra processor keys can cause
    # get_text_features to return BaseModelOutputWithPooling instead of a tensor.
    text_inputs = {k: v.to(device) for k, v in inputs.items()
                   if k in ("input_ids", "attention_mask")}
    with torch.no_grad():
        feat = model.get_text_features(**text_inputs)
    # FashionCLIP wraps output in BaseModelOutputWithPooling
    if not isinstance(feat, torch.Tensor):
        feat = feat.pooler_output
    feat = feat / feat.norm(dim=-1, keepdim=True)
    return feat.cpu().numpy().astype(np.float32)


def stage1_retrieve(query: str, state: dict, n_candidates: int) -> list[tuple[str, float]]:
    """
    Stage 1: embed query → pure-numpy cosine similarity → top-N candidates.

    Uses matrix multiplication (query_vec @ embeddings.T) for ANN search.
    This is equivalent to FAISS IndexFlatIP but avoids the FAISS-PyTorch
    OpenMP conflict on macOS. At 3,200 vectors it's equally fast; swap back
    to FAISS for datasets > 100K images.

    Returns list of (image_name, cosine_score) sorted descending.
    """
    qvec = embed_query(query, state)                         # (1, D)
    embeddings = state["embeddings"]                         # (N, D)
    scores = (qvec @ embeddings.T).squeeze(0)                # (N,)
    top_indices = np.argpartition(scores, -n_candidates)[-n_candidates:]
    top_indices = top_indices[np.argsort(scores[top_indices])[::-1]]  # sort desc
    return [
        (state["image_names"][i], float(scores[i]))
        for i in top_indices
    ]


# ── Stage 2: Cross-Encoder Re-Ranker ─────────────────────────────────────────

def blip_itm_score(image_path: Path, query: str, state: dict) -> float:
    """
    Score a single (image, text) pair using BLIP's Image-Text Matching head.
    Returns probability in [0, 1] that the image matches the text.
    """
    try:
        image = Image.open(image_path).convert("RGB")
        inputs = state["blip_processor"](
            images=image, text=query, return_tensors="pt"
        )
        inputs = {k: v.to(state["device"]) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = state["blip_model"](**inputs, use_itm_head=True)
        # outputs.itm_score shape: (1, 2) — logits [no_match, match]
        match_prob = torch.nn.functional.softmax(outputs.itm_score, dim=-1)[0, 1].item()
        return match_prob
    except Exception as exc:
        print(f"[warn] BLIP score failed for {image_path.name}: {exc}", file=sys.stderr)
        return 0.0


def stage2_rerank(
    candidates: list[tuple[str, float]],
    query: str,
    state: dict,
) -> list[dict]:
    """
    Stage 2: re-rank Stage-1 candidates with BLIP-ITM cross-encoder.
    Returns result dicts sorted descending by ITM score.
    """
    results = []
    for i, (image_name, clip_score) in enumerate(candidates):
        image_path = RAW_DIR / image_name
        itm_score = blip_itm_score(image_path, query, state)
        results.append({
            "image": image_name,
            "path": str(image_path),
            "clip_score": clip_score,
            "itm_score": itm_score,
        })
        if (i + 1) % 10 == 0:
            print(f"[retriever]   BLIP scored {i+1}/{len(candidates)} candidates …",
                  flush=True)

    results.sort(key=lambda r: (r["itm_score"], r["clip_score"]), reverse=True)
    return results


# ── Public API ────────────────────────────────────────────────────────────────

def search(
    query: str,
    state: dict,
    top_k: int = 5,
    n_candidates: int = 50,
) -> list[dict]:
    """
    Retrieve the top-k most relevant images for a natural-language query.

    Parameters
    ----------
    query        : Natural language description.
    state        : Models dict from load_models().
    top_k        : Number of final results to return (default: 5).
    n_candidates : Stage-1 candidate pool size (default: 50).

    Returns
    -------
    List of result dicts:  image | path | clip_score | itm_score
    """
    print(f'\n[retriever] Query: "{query}"', flush=True)
    print(f"[retriever] Stage 1 → top-{n_candidates} candidates via FAISS …", flush=True)
    candidates = stage1_retrieve(query, state, n_candidates)
    print(f"[retriever] Stage 2 → re-ranking {len(candidates)} with BLIP-ITM …", flush=True)
    ranked = stage2_rerank(candidates, query, state)
    top_results = ranked[:top_k]
    _print_results(top_results, top_k, query)
    return top_results


def _print_results(results: list[dict], top_k: int, query: str) -> None:
    print(f"\n{'─' * 65}", flush=True)
    print(f"  TOP-{top_k} RESULTS  ·  \"{query}\"", flush=True)
    print(f"{'─' * 65}", flush=True)
    for rank, r in enumerate(results, 1):
        print(
            f"  #{rank:>2}  CLIP={r['clip_score']:.4f}  ITM={r['itm_score']:.4f}"
            f"  {r['image']}",
            flush=True,
        )
    print(f"{'─' * 65}\n", flush=True)


# ── CLI ────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Two-stage fashion image retrieval (FashionCLIP + BLIP-ITM)."
    )
    parser.add_argument(
        "query",
        nargs="?",
        type=str,
        default=None,
        help="Natural-language search query.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of final results to return (default: 5).",
    )
    parser.add_argument(
        "--candidates",
        type=int,
        default=50,
        help="Stage-1 FAISS candidate pool size (default: 50).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Torch device ('cuda', 'cpu'). Auto-detected by default.",
    )
    parser.add_argument(
        "--eval",
        action="store_true",
        help="Run all 5 benchmark evaluation queries.",
    )
    args = parser.parse_args()

    if not args.query and not args.eval:
        parser.print_help()
        sys.exit(0)

    device = args.device or _auto_device()
    state = load_models(device)

    if args.eval:
        print("\n" + "═" * 65, flush=True)
        print("  BENCHMARK EVALUATION — 5 Standard Queries", flush=True)
        print("═" * 65, flush=True)
        for query in EVAL_QUERIES:
            search(query, state, top_k=args.top_k, n_candidates=args.candidates)
    else:
        search(args.query, state, top_k=args.top_k, n_candidates=args.candidates)


if __name__ == "__main__":
    main()
