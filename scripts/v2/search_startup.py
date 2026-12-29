"""Exercise the same lazy search components as the v2 HTTP handlers."""
from __future__ import annotations


def warm_index():
    # Import with the same module name as tools.search.semantic. The legacy
    # top-level 'rag_tools' import owns a separate collection cache.
    from scripts.rag_tools import _get_chroma_collection_with_embedder
    col = _get_chroma_collection_with_embedder()
    # Getting a collection handle alone leaves the HNSW segments cold.
    col.query(query_texts=["warmup"], n_results=1)


def warm_reranker():
    from scripts.v2.scoring import REGISTRY, ScoringQuery
    rk = REGISTRY.get("bge_reranker")
    if rk is not None:
        rk.compute(ScoringQuery(kind="retrieval_rerank", target="warmup probe",
                                candidates=[("warm", "a short representative passage for warmup")]))
