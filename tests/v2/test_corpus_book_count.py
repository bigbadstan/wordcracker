"""Live raw corpus totals must not depend on a running or warm index."""
from __future__ import annotations

import pytest

from scripts.v2 import rag_v2, tool_registry
from scripts.v2.evidence_render import render_evidence
from scripts.v2.planner import entities, intent, plan
from scripts.v2.tools.corpus_meta import overview


QUESTION = "Сколько книг в корпусе?"


@pytest.fixture
def raw(tmp_path, monkeypatch):
    monkeypatch.setattr(overview, "RAW_DIR", tmp_path)
    monkeypatch.setattr(overview, "RSYNC_DIR", tmp_path / "mirror")
    monkeypatch.setattr(overview, "DERIVED_DIR", tmp_path / "derived")
    for name in ("pg1.txt", "pg50000.txt", "u7.txt", "other.txt", "pg85.txt.tmp"):
        (tmp_path / name).touch()
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "pg123.txt").touch()
    return tmp_path


@pytest.mark.parametrize("text", [
    QUESTION, "Сколько книг в базе?", "Сколько книг всего?", "Сколько у тебя книжек?",
    "How many books in the corpus?", "How many books are there in your collection?",
])
def test_plain_totals_use_only_the_live_count(text):
    p = plan.build(intent.classify(text).label, entities.extract(text))
    assert p.intent == "corpus_meta"
    assert [(s.tool, s.args) for s in p.steps] == [("corpus_overview", {"count_only": True})]


@pytest.mark.parametrize("text", [
    "Сколько книг в корпусе и сколько авторов?", "сколько книг за 1750–1900 годы",
    "Сколько книг проиндексировано?", "прогресс индексации", "какой период в корпусе",
    "How many books in the corpus are in English?", "corpus stats",
])
def test_diagnostics_and_qualified_totals_keep_the_full_overview(text):
    p = plan.build("corpus_meta", entities.extract(text))
    assert p.steps[0].args == {}


def test_same_files_as_full_overview_and_no_stale_counts(raw, monkeypatch):
    # Simulate an active reindex to avoid opening a Chroma client.
    monkeypatch.setattr(overview, "_pgrep_alive", lambda _: True)
    monkeypatch.setattr(overview, "_corpus_period_min_max", lambda: (None, None, None))
    monkeypatch.setattr("scripts.rag_tools._metadata_df", lambda: None)
    full = overview.corpus_overview()
    expected_pg = len(list(raw.glob("pg*.txt")))
    expected_uploads = len(list(raw.glob("u*.txt")))
    direct = tool_registry.dispatch("corpus_overview", {"count_only": True})
    assert direct.ok and full.ok
    assert direct.data == {"raw_books_available": expected_pg + expected_uploads,
                           "raw_books_pg": expected_pg, "raw_books_user_uploads": expected_uploads}
    assert all(full.data[key] == val for key, val in direct.data.items())
    assert direct.coverage.books_total == direct.coverage.books_matched == 3
    (raw / "pg2.txt").touch()
    (raw / "pg3.txt").mkdir()  # not a source file
    updated = tool_registry.dispatch("corpus_overview", {"count_only": True})
    assert updated.data["raw_books_available"] == 4
    assert updated.data["raw_books_pg"] == 3


def test_ask_and_stream_return_exact_totals_without_mirror_index_or_model(raw, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("A plain count must not wait for unrelated services")

    (raw / "mirror").mkdir()
    monkeypatch.setattr(overview.Path, "rglob", unexpected)
    monkeypatch.setattr(overview, "_pgrep_alive", unexpected)
    monkeypatch.setattr(overview, "_corpus_period_min_max", unexpected)
    monkeypatch.setattr(rag_v2, "_llm_render", unexpected)
    monkeypatch.setattr("requests.sessions.Session.request", unexpected)
    monkeypatch.setattr(rag_v2.obs_mod, "log_request", lambda row: None)
    research = {"version": 1, "source": None, "selected": []}
    response = rag_v2.ask(QUESTION, research=research)
    assert response["stop_reason"] == "complete" and not response["partial"]
    assert response["critic"]["source"] == "evidence"
    assert "Книг в корпусе — **3**" in response["answer"]
    assert "Gutenberg — 2" in response["answer"] and "загрузок — 1" in response["answer"]
    snapshot = response["research"]["result"]
    assert snapshot["tables"][0]["rows"] == [[3, 2, 1]]
    events = list(rag_v2.ask_stream("How many books in the corpus?", research=research))
    assert events[-1]["stop_reason"] == "complete" and not events[-1]["partial"]
    assert "Books in the corpus — **3**" in next(e["text"] for e in events if e["event"] == "answer")
    assert next(e for e in events if e["event"] == "critic")["numeric_audit_mismatches"] == 0


def test_missing_is_not_empty_and_inconsistent_counts_are_not_rendered(tmp_path, monkeypatch):
    p = plan.build("corpus_meta", entities.extract(QUESTION))
    monkeypatch.setattr(overview, "RAW_DIR", tmp_path)
    empty = overview.corpus_overview(count_only=True)
    assert empty.ok and "**0**" in render_evidence(p, [empty])
    empty.data["raw_books_available"] = 5
    assert "подтвердить" in render_evidence(p, [empty])
    monkeypatch.setattr(overview, "RAW_DIR", tmp_path / "not-mounted")
    missing = overview.corpus_overview(count_only=True)
    assert not missing.ok and missing.data is None
    assert "подтвердить" in render_evidence(p, [missing])
    assert str(tmp_path) not in missing.error.message


def test_deadline_does_not_become_a_partial_count(raw, monkeypatch):
    def expired():
        raise TimeoutError("cancelled")

    monkeypatch.setattr(overview, "check_deadline", expired)
    result = tool_registry.dispatch("corpus_overview", {"count_only": True})
    assert not result.ok and result.error.type == "timeout" and result.data is None
