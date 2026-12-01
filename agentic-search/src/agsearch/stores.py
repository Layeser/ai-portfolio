"""Four search back-ends behind one interface: `search(query, k) -> list[Hit]`.

    keyword   Elasticsearch, BM25 on the passage text
    semantic  Qdrant, cosine similarity on bge-small embeddings
    pinecone  Pinecone (Pinecone Local, the official emulator), same embeddings
    hybrid    Elasticsearch BM25 and Qdrant fused with Reciprocal Rank Fusion

In-memory versions of the keyword and semantic stores exist for the tests and for running without Docker.
"""

from __future__ import annotations

import math
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from agsearch.corpus import Passage

INDEX = "wiki"


@dataclass
class Hit:
    id: str
    text: str
    score: float
    source: str


@dataclass
class Timed:
    hits: list[Hit]
    ms: float
    details: dict = field(default_factory=dict)


class Store(Protocol):
    name: str

    def search(self, query: str, k: int = 5) -> list[Hit]: ...


def timed(store: Store, query: str, k: int = 5) -> Timed:
    t0 = time.perf_counter()
    hits = store.search(query, k)
    return Timed(hits, (time.perf_counter() - t0) * 1000)


# ---------------------------------------------------------------------------------------------------- fusion
def rrf(rankings: list[list[Hit]], k: int = 5, c: int = 60) -> list[Hit]:
    """Reciprocal Rank Fusion: score(d) = sum over rankings of 1 / (c + rank). Scales of the scores never mix."""
    scores: dict[str, float] = {}
    first: dict[str, Hit] = {}
    for ranking in rankings:
        for rank, h in enumerate(ranking, 1):
            scores[h.id] = scores.get(h.id, 0.0) + 1.0 / (c + rank)
            first.setdefault(h.id, h)
    best = sorted(scores, key=scores.get, reverse=True)[:k]
    return [Hit(i, first[i].text, scores[i], "hybrid") for i in best]


class Hybrid:
    name = "hybrid"

    def __init__(self, keyword: Store, semantic: Store, depth: int = 20):
        self.keyword, self.semantic, self.depth = keyword, semantic, depth

    def search(self, query: str, k: int = 5) -> list[Hit]:
        return rrf([self.keyword.search(query, self.depth), self.semantic.search(query, self.depth)], k)


# ------------------------------------------------------------------------------------------------ in memory
_TOKEN = re.compile(r"\w+")


def tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class MemoryBM25:
    """Okapi BM25 (k1 = 1.2, b = 0.75), the same formula Elasticsearch uses by default."""

    name = "keyword"

    def __init__(self, passages: list[Passage], k1: float = 1.2, b: float = 0.75):
        self.passages, self.k1, self.b = passages, k1, b
        self.docs = [Counter(tokens(p.text)) for p in passages]
        self.lens = np.array([sum(d.values()) for d in self.docs], dtype=float)
        df = Counter(t for d in self.docs for t in d)
        n = len(passages)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def search(self, query: str, k: int = 5) -> list[Hit]:
        avg = self.lens.mean()
        scores = np.zeros(len(self.docs))
        for t in set(tokens(query)):
            if t not in self.idf:
                continue
            tf = np.array([d.get(t, 0) for d in self.docs], dtype=float)
            scores += self.idf[t] * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * self.lens / avg))
        best = np.argsort(-scores)[:k]
        return [Hit(self.passages[i].id, self.passages[i].text, float(scores[i]), self.name) for i in best if scores[i] > 0]


class MemoryDense:
    name = "semantic"

    def __init__(self, passages: list[Passage], vectors: np.ndarray, embed):
        self.passages, self.vectors, self.embed = passages, vectors, embed

    def search(self, query: str, k: int = 5) -> list[Hit]:
        sims = self.vectors @ self.embed(query)
        best = np.argsort(-sims)[:k]
        return [Hit(self.passages[i].id, self.passages[i].text, float(sims[i]), self.name) for i in best]


# --------------------------------------------------------------------------------------------------- servers
class Elastic:
    name = "keyword"

    def __init__(self, url: str = "http://localhost:9200"):
        from elasticsearch import Elasticsearch

        self.es = Elasticsearch(url, request_timeout=30)

    def index(self, passages: list[Passage]) -> None:
        from elasticsearch.helpers import bulk

        if self.es.indices.exists(index=INDEX):
            self.es.indices.delete(index=INDEX)
        self.es.indices.create(index=INDEX, mappings={"properties": {"text": {"type": "text", "analyzer": "english"}}})
        bulk(self.es, ({"_index": INDEX, "_id": p.id, "text": p.text} for p in passages), refresh=True)

    def search(self, query: str, k: int = 5) -> list[Hit]:
        res = self.es.search(index=INDEX, query={"match": {"text": query}}, size=k)
        return [Hit(h["_id"], h["_source"]["text"], h["_score"], self.name) for h in res["hits"]["hits"]]


class Qdrant:
    name = "semantic"

    def __init__(self, embed, url: str = "http://localhost:6333"):
        from qdrant_client import QdrantClient

        self.client, self.embed = QdrantClient(url=url, timeout=30), embed

    def index(self, passages: list[Passage], vectors: np.ndarray) -> None:
        from qdrant_client.models import Distance, PointStruct, VectorParams

        if self.client.collection_exists(INDEX):
            self.client.delete_collection(INDEX)
        self.client.create_collection(INDEX, vectors_config=VectorParams(size=vectors.shape[1], distance=Distance.COSINE))
        for s in range(0, len(passages), 512):
            self.client.upsert(INDEX, points=[PointStruct(id=int(p.id[1:]), vector=v.tolist(),
                                                          payload={"pid": p.id, "text": p.text})
                                              for p, v in zip(passages[s:s + 512], vectors[s:s + 512], strict=True)])

    def search(self, query: str, k: int = 5) -> list[Hit]:
        res = self.client.query_points(INDEX, query=self.embed(query).tolist(), limit=k, with_payload=True).points
        return [Hit(p.payload["pid"], p.payload["text"], p.score, self.name) for p in res]


class PineconeLocal:
    """Pinecone through Pinecone Local, the official emulator, with Pinecone's REST API (control plane for the index,
    data plane for upsert and query). The same calls work against the cloud service with an API key."""

    name = "pinecone"

    def __init__(self, embed, host: str = "http://localhost:5080", api_key: str = "pclocal"):
        import httpx

        self.embed, self.host = embed, host.rstrip("/")
        self.http = httpx.Client(headers={"Api-Key": api_key, "X-Pinecone-API-Version": "2025-04"}, timeout=60)
        self._data = None

    def _data_url(self) -> str:
        if self._data is None:
            h = self.http.get(f"{self.host}/indexes/{INDEX}").raise_for_status().json()["host"]
            self._data = h if h.startswith("http") else f"http://{h}"
        return self._data

    def index(self, passages: list[Passage], vectors: np.ndarray) -> None:
        if self.http.get(f"{self.host}/indexes/{INDEX}").status_code == 200:
            self.http.delete(f"{self.host}/indexes/{INDEX}").raise_for_status()
        self.http.post(f"{self.host}/indexes", json={
            "name": INDEX, "dimension": int(vectors.shape[1]), "metric": "cosine",
            "spec": {"serverless": {"cloud": "aws", "region": "us-east-1"}}}).raise_for_status()
        self._data = None
        for _ in range(30):  # wait until the index is ready
            if self.http.get(f"{self.host}/indexes/{INDEX}").json().get("status", {}).get("ready"):
                break
            time.sleep(1)
        for s in range(0, len(passages), 200):
            batch = [{"id": p.id, "values": v.tolist(), "metadata": {"text": p.text}}
                     for p, v in zip(passages[s:s + 200], vectors[s:s + 200], strict=True)]
            self.http.post(f"{self._data_url()}/vectors/upsert", json={"vectors": batch}).raise_for_status()

    def search(self, query: str, k: int = 5) -> list[Hit]:
        res = self.http.post(f"{self._data_url()}/query", json={
            "vector": self.embed(query).tolist(), "topK": k, "includeMetadata": True}).raise_for_status().json()
        return [Hit(m["id"], m["metadata"]["text"], m["score"], self.name) for m in res["matches"]]
