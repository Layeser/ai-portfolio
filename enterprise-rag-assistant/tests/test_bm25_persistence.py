"""The BM25 index is computed once at build time, saved, and reloaded as is (offline / online split)."""

import pickle

from ragassist.retrieval import HybridRetriever


def test_bm25_is_saved_at_build_and_reloaded_identically(tmp_path):
    built = HybridRetriever.build(index_dir=tmp_path, with_models=False)
    assert (tmp_path / "bm25.pkl").exists()
    loaded = HybridRetriever.load(index_dir=tmp_path, with_models=False)
    query = "plafond repas mission Madrid"
    assert [h.chunk.chunk_id for h in loaded.bm25_search(query, 5)] == \
           [h.chunk.chunk_id for h in built.bm25_search(query, 5)]


def test_stale_bm25_file_is_ignored_and_rebuilt(tmp_path):
    HybridRetriever.build(index_dir=tmp_path, with_models=False)
    with open(tmp_path / "bm25.pkl", "wb") as f:
        pickle.dump({"n_chunks": -1, "bm25": None}, f)  # written for another corpus
    loaded = HybridRetriever.load(index_dir=tmp_path, with_models=False)
    assert loaded.bm25 is not None and loaded.bm25_search("repas", 3)
