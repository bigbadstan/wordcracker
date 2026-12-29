"""Contract checks for metadata and generation boundaries."""
from unittest.mock import Mock, patch

from scripts.v2._types import ToolResult
from scripts.v2.tools.search import hybrid


def test_language_codes_are_tokens_and_unknowns_do_not_displace_matches():
    lex = [{"id": pg} for pg in ("PG1", "PG2", "PG3")]
    with patch.object(hybrid, "dispatch", side_effect=[
        ToolResult.success("lexical_search", {"matches": lex}),
        ToolResult.success("semantic_search", {"results": []}),
    ]), patch("scripts.v2.tools.search.lexical._title_lookup", return_value={
        "PG2": {"language": "['ben']"}, "PG3": {"language": "['eng', 'fr']"},
    }):
        result = hybrid.hybrid_search("rain", lang="en", k=2)
    rows = result.data["matches"]
    assert [r["pg_id"] for r in rows] == ["PG3", "PG1"]
    assert rows[-1]["language_unverified"]
    assert any(w.code == "language_unverified" for w in result.warnings)


def test_truncated_warmup_does_not_claim_success():
    import scripts.chat_server as chat
    response = Mock()
    response.content = b'{"response":"partial","done":true,"done_reason":"length"}'
    with patch("requests.post", return_value=response), patch("builtins.print") as log, \
            patch.dict("sys.modules", {"spacy": None, "chromadb": None}), \
            patch("scripts.v2.scoring.REGISTRY", {}), patch.object(chat, "_READY"):
        chat._warmup()
    assert any("ollama warmup failed" in str(c) for c in log.call_args_list)
    assert not any("ollama " in str(c) and " warmed in " in str(c) for c in log.call_args_list)


def test_topic_query_does_not_score_snippet_windows_for_every_stopword():
    import sqlite3
    from contextlib import closing
    from scripts.v2.tools.search import lexical

    with closing(sqlite3.connect(":memory:")) as db:
        db.row_factory = sqlite3.Row
        db.executescript("""
            CREATE TABLE documents (id TEXT, path TEXT, text TEXT);
            CREATE VIRTUAL TABLE documents_fts USING fts5(text, content='documents');
            INSERT INTO documents VALUES ('PG1', 'one', 'wind and rain and thunder'),
                                         ('PG2', 'two', 'rain and thunder'),
                                         ('PG3', 'three', 'rain alone');
            INSERT INTO documents_fts(documents_fts) VALUES ('rebuild');
        """)
        expected = db.execute("SELECT rowid, bm25(documents_fts) FROM documents_fts "
                              "WHERE documents_fts MATCH 'rain and thunder' ORDER BY 2, 1").fetchall()
        sql = []
        db.set_trace_callback(sql.append)
        with patch.object(lexical, "_connect", return_value=db), patch.object(lexical, "_title_lookup", return_value={}):
            rows = lexical.lexical_search("rain and thunder", k=2).data["matches"]
        assert [(r["pg_id"], r["score"]) for r in rows] == [(f"PG{n}", score) for n, score in expected]
        assert all("[thunder]" in r["snippet"] for r in rows)
        assert not any("snippet(documents_fts" in statement for statement in sql)


def test_partial_search_warning_contains_no_upstream_exception():
    with patch.object(hybrid, "dispatch", side_effect=[
        ToolResult.fail("lexical_search", "internal", "private diagnostic"),
        ToolResult.success("semantic_search", {"results": [{"pg_id": "PG3", "text": "fog"}]}),
    ]):
        result = hybrid.hybrid_search("fog")
    assert result.warnings
    assert "private diagnostic" not in str(result.warnings)
