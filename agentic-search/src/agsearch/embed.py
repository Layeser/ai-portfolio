"""Dense embeddings with BAAI/bge-small-en-v1.5 (384 dimensions), cached on disk for the corpus."""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from agsearch.corpus import DATA, Passage

MODEL = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "  # bge's instruction for queries


@lru_cache(maxsize=1)
def model(device: str | None = None):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(MODEL, device=device or "cpu")


def passages(ps: list[Passage], device: str | None = None) -> np.ndarray:
    cache = DATA / f"emb_{MODEL.split('/')[-1]}_{len(ps)}.npy"
    if cache.exists():
        return np.load(cache)
    vecs = model(device).encode([p.text for p in ps], batch_size=64, normalize_embeddings=True,
                                show_progress_bar=True).astype(np.float32)
    np.save(cache, vecs)
    return vecs


def query(text: str) -> np.ndarray:
    return model().encode(QUERY_PREFIX + text, normalize_embeddings=True).astype(np.float32)
