"""Readiness cannot precede the first use of the v2 search index."""
from unittest.mock import Mock

from api import main
from scripts import rag_tools
from scripts.v2 import scoring


def test_api_loads_actual_search_path_before_readiness(monkeypatch):
    steps = []
    def query(**params):
        assert not main._warm["embedder"]
        assert params == {"query_texts": ["warmup"], "n_results": 1}
        steps.append("index")

    def predict(payload):
        assert not main._warm["embedder"] and payload.kind == "retrieval_rerank"
        steps.append("rank")

    monkeypatch.setattr(main, "_warm", {"embedder": False})
    monkeypatch.setattr(rag_tools, "_get_chroma_collection_with_embedder", lambda: Mock(query=query))
    monkeypatch.setitem(scoring.REGISTRY, "bge_reranker", Mock(compute=predict))
    main._warmup()
    assert steps == ["index", "rank"] and main._warm["embedder"]


def test_a_collection_handle_without_a_working_index_is_not_ready(monkeypatch):
    collection = Mock()
    collection.query.side_effect = RuntimeError("cannot read segments")
    monkeypatch.setattr(main, "_warm", {"embedder": True})
    monkeypatch.setattr(rag_tools, "_get_chroma_collection_with_embedder", lambda: collection)
    main._warmup()
    assert not main._warm["embedder"]


def test_optional_reranker_failure_does_not_disable_search(monkeypatch):
    monkeypatch.setattr(main, "_warm", {"embedder": False})
    monkeypatch.setattr(rag_tools, "_get_chroma_collection_with_embedder", Mock())
    plugin = Mock()
    plugin.compute.side_effect = RuntimeError("optional component unavailable")
    monkeypatch.setitem(scoring.REGISTRY, "bge_reranker", plugin)
    main._warmup()
    assert main._warm["embedder"]
