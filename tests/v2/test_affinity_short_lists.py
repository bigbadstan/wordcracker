"""Short affinity lists should be prefixes of the standard 30-row query."""
import pytest

from scripts.v2.tools.authors import affinity
from scripts.v2.tools.books import affinity_book
from scripts import rag_tools, learning_tools


@pytest.fixture(params=["book", "author"])
def scope(request, monkeypatch):
    # Simulate a surname and a second name caught only by the very last
    # filter. No token files, dictionaries, or spaCy model required.
    def drop(rows, name):
        kept = [row for row in rows if row["word"] != name]
        return kept, len(rows) - len(kept)

    if request.param == "author":
        module, engine = affinity, rag_tools
        tool, key = affinity.affinity_by_author, "^Example,"
        monkeypatch.setattr(module, "_author_token_files", lambda _: [])
        monkeypatch.setattr(module, "filter_by_cap_ratio",
                            lambda rows, files: (*drop(rows, "name2"), True))
    else:
        module, engine = affinity_book, learning_tools
        tool, key = affinity_book.affinity_by_book, "PG10"
        monkeypatch.setattr(module, "filter_propn_dominance",
                            lambda rows: drop(rows, "name2"))
    monkeypatch.setattr(module, "filter_surnames", lambda rows: drop(rows, "name1"))
    monkeypatch.setattr(module, "filter_toponyms", lambda rows: (rows, 0))
    calls = []

    def ranked(**kwargs):
        calls.append(kwargs)
        top = kwargs["top"]
        # Only every eighth candidate matches the requested part of speech.
        # The first 40 candidates thus yield five rows, including both names.
        words = ["name1", "word1", "word2", "name2"] + [f"word{i}" for i in range(3, 50)]
        if kwargs["pos_filter"]:
            words = [w for i, w in enumerate(words) if i * 8 < top * 8]
        return {"top": [{"word": w, "g2": 100 - i} for i, w in enumerate(words[:top])]}

    monkeypatch.setattr(engine, tool.__name__, ranked)
    return tool, key, calls


@pytest.mark.parametrize("pos", [["ADJ"], None])
def test_short_affinity_is_prefix_after_all_filters(scope, pos):
    tool, key, calls = scope
    kwargs = dict(pos_filter=pos, min_corpus_count=1200, min_ll=22.5, sort_by="logratio")
    ordinary = tool(key, top=30, **kwargs)
    assert calls[0]["top"] == 30
    assert ordinary.data["top_returned"] == 28
    assert ordinary.data["top_requested"] == 30
    assert [warning.code for warning in ordinary.warnings] == ["under_filled"]
    for n in (5, 1, 29):
        result = tool(key, top=n, **kwargs)
        expected = ordinary.data["top"][:n]
        assert result.data["top"] == expected
        assert calls[-1] == calls[0]
        assert result.query == dict(ordinary.query, top=n)
        assert result.data["top_requested"] == n
        assert result.data["top_returned"] == len(expected)
        assert result.view.payload["rows"] == ordinary.view.payload["rows"][:n]
        assert result.view.payload["count_requested"] == n
        assert result.view.provenance.requested["top"] == n
        assert result.view.provenance.returned["count"] == len(expected)
        assert [w.code for w in result.warnings] == (["under_filled"] if n > 28 else [])
        if tool is affinity.affinity_by_author:
            assert result.data["words"] == expected
            assert result.data["clean"] is True
    assert len(calls) == 4
    assert tool(key, top=35, **kwargs).data["top_returned"] == 33
    assert calls[-1]["top"] == 35
