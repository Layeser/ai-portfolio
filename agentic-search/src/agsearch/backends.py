"""The stores the agents use, on the Docker services (default) or in memory (no Docker)."""

from __future__ import annotations

import os

from agsearch import corpus, embed
from agsearch.stores import Elastic, Hybrid, MemoryBM25, MemoryDense, PineconeLocal, Qdrant


def servers(semantic: str = "qdrant") -> dict:
    keyword = Elastic(os.getenv("ES_URL", "http://localhost:9200"))
    dense = (PineconeLocal(embed.query, os.getenv("PINECONE_HOST", "http://localhost:5080")) if semantic == "pinecone"
             else Qdrant(embed.query, os.getenv("QDRANT_URL", "http://localhost:6333")))
    return {"keyword": keyword, "semantic": dense, "hybrid": Hybrid(keyword, dense)}


def memory() -> dict:
    ps = corpus.passages()
    keyword, dense = MemoryBM25(ps), MemoryDense(ps, embed.passages(ps), embed.query)
    return {"keyword": keyword, "semantic": dense, "hybrid": Hybrid(keyword, dense)}
