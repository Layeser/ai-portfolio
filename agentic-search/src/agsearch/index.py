"""Index the corpus in Elasticsearch, Qdrant and Pinecone Local (`make up` first).

    python -m agsearch.index
"""

from __future__ import annotations

import time

from agsearch import corpus, embed
from agsearch.stores import Elastic, PineconeLocal, Qdrant


def main() -> None:
    ps = corpus.passages()
    vecs = embed.passages(ps)
    for name, store, args in (("elasticsearch", Elastic(), (ps,)), ("qdrant", Qdrant(embed.query), (ps, vecs)),
                              ("pinecone", PineconeLocal(embed.query), (ps, vecs))):
        t0 = time.perf_counter()
        store.index(*args)
        print(f"{name}: {len(ps)} passages indexed in {time.perf_counter() - t0:.1f} s")


if __name__ == "__main__":
    main()
