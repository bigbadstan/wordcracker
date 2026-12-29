"""Offline word-set actions. Fixtures contain neither model calls nor corpus files."""
import json
import sqlite3

import pandas as pd
import pytest

from scripts import rag_tools as rt
from scripts.v2 import research_tools as ops
from scripts.v2.build_fts_index import DDL
from scripts.v2.entity_resolver_v6 import prominence
from scripts.v2.numeric_audit import audit_numbers
from scripts.v2.table_extract import extract_tables
from scripts.v2.tool_registry import dispatch
from scripts.v2.tools.search import lexical
from scripts.v2.tools.words import usage


@pytest.fixture
def books(monkeypatch, tmp_path):
    monkeypatch.setattr(prominence, "_prom_state", {"data": None})
    frame = pd.DataFrame([
        ("PG3333", "Dickens, Charles", "en", "Rain | book", 100),
        ("PG2", "Dickens, Charles", "['en']", "Snow", 99),
        ("PG3", "Dickens, Mary", "en", "Namesake", 98),
        ("PG4", "Wilde, Oscar", "en", "Sun", 97),
        ("PG5", "Dickens, Charles", "fr", "France", 200),
        ("U1", "Dickens, Charles", "en", "Private", 201),
    ], columns=["id", "author", "language", "title", "downloads"])
    monkeypatch.setattr(rt, "_metadata_df", lambda: frame)
    monkeypatch.setattr(rt, "RAW_DIR", tmp_path)
    monkeypatch.setattr(rt, "CORPUS_COUNTS", tmp_path / "corpus.csv")
    monkeypatch.setattr(rt, "_counts_path", lambda book: tmp_path / f"{book}.tsv")
    monkeypatch.setattr(lexical, "FTS_DB_PATH", tmp_path / "test.sqlite")
    rt.CORPUS_COUNTS.write_text("word,count\nrain,30\nsun,10\nsnow,160\n")
    for pg, count in zip(frame.id, (2, 3, 100, 20, 200, 900)):
        rt._counts_path(pg).write_text(f"rain\t{count}\nsnow\t5\n")
    (tmp_path / "pg3333.txt").write_text(
        "sun\n*** START OF THE PROJECT GUTENBERG EBOOK TEST ***\n"
        "The train came. Rain began. <b>Bright</b> day. [Click](bad)\n"
        "*** END OF THE PROJECT GUTENBERG EBOOK TEST ***\nsun")
    (tmp_path / "pg2.txt").write_text("A snowboard ready for the snow.")
    (tmp_path / "pg5.txt").write_text("We must never cite the word sun.")
    (tmp_path / "u1.txt").write_text("User secrets and sun.")
    return tmp_path


def _run(action, words, **params):
    plan = ops.plan_action("Пример", action, words, params)
    step, = plan.steps
    result = dispatch(step.tool, step.args)
    assert result.ok, result.error
    text = ops.render_action(plan, [result], True)
    assert text and "Не удалось" not in text
    report = audit_numbers(text, [result.to_dict()], intent=plan.intent)
    assert not report.mismatches, report.mismatches
    if result.data["rows"]:
        table, = extract_tables(result.tool, result.data)
        assert [r[table["columns"].index("word")] for r in table["rows"]] == [
            r["word"] for r in result.data["rows"]]
    return result, text


def test_compare_same_forms_one_pass_per_source_and_zero_is_not_unknown(books):
    r, text = _run("compare", ["rain", "sun", "missing"], author="Диккенс")
    assert r.data["left"] == {"author": "Dickens, Charles", "books": 2, "matched": 2, "tokens": 15}
    assert r.data["right"] == {"tokens": 200}
    assert r.data["rows"][0] == {"word": "rain", "count_a": 5, "count_b": 30,
                                 "per_million_a": 333333.333333, "per_million_b": 150000}
    assert r.data["rows"][1]["count_a"] == 0
    assert not r.data["partial"]
    assert "Dickens, Charles" in text and "SPGC" in text


def test_compare_two_distinct_authors_and_disclose_missing_books(books):
    rt.CORPUS_COUNTS.unlink()
    rt._counts_path("PG2").unlink()
    r, text = _run("compare", ["rain"], author="Charles Dickens", author2="Уайльд")
    assert r.data["rows"][0]["count_b"] == 20
    assert r.data["rows"][0]["per_million_b"] == 800000
    assert r.data["left"]["books"] == 1
    assert r.data_validity == "partial"
    assert "Wilde, Oscar" in text and "1 из 2" in text


@pytest.mark.parametrize("name", ["Dickensxxx", "Wells", "Wilde and Dickens"])
def test_unknown_or_ambiguous_author_does_not_widen_to_corpus(books, name):
    result = ops.research_word_set("compare", ["sun"], author=name)
    assert not result.ok and result.error.type == "not_found"


def test_examples_exact_token_source_and_full_scope_miss(books):
    r, text = _run("examples", ["rain", "sun", "snow"], pg_id="PG3333")
    first, second, third = r.data["rows"]
    assert "Rain began." in first["excerpt"]
    assert all(r["excerpt"] is None for r in (second, third))
    assert not r.data["partial"]
    assert "https://www.gutenberg.org/ebooks/3333" in text and "Dickens, Charles" in text
    assert "<b>" not in text and "[Click]" not in text
    r, _ = _run("examples", ["snow", "rain"], author="Dickens")
    assert [row["pg_id"] for row in r.data["rows"]] == ["PG2", "PG3333"]


def test_global_fts_never_reads_user_uploads_or_other_languages(books):
    with sqlite3.connect(lexical.FTS_DB_PATH) as db:
        db.executescript(DDL)
        for pid in ("U1", "PG5", "PG4"):
            excerpt = "The sun has risen."
            db.execute("INSERT INTO documents VALUES (?,?,?,?,?)", (pid, "x", 0, excerpt, len(excerpt)))
    db.close()
    r, text = _run("examples", ["sun", "neverseen"])
    assert r.data["rows"][0]["pg_id"] == "PG4"
    assert r.data_validity == "partial"
    assert "U1" not in text and "PG5" not in text


def test_common_keeps_only_matching_rows_and_reports_unknown(monkeypatch):
    monkeypatch.setattr(usage, "_lookup", {"sun": 4.0, "cold": 3.99, "unk": 0}.__getitem__)
    r, text = _run("common", ["sun", "cold", "unk"])
    assert [row["word"] for row in r.data["rows"]] == ["sun"]
    assert "unk" in text and "CC BY-SA" in text and "2021" in text
    r, _ = _run("common", ["cold", "unk"])
    assert r.data["rows"] == [] and not r.data["partial"]


class _Reply:
    def __init__(self, content, reason="stop"):
        self.closed = False
        self.content = content
        self.reason = reason

    def raise_for_status(self):
        pass

    def iter_lines(self):
        yield json.dumps({"message": {"thinking": "secret"}, "done": False}).encode()
        yield json.dumps({"message": {"content": self.content}, "done": False}).encode()
        yield json.dumps({"done": True, "done_reason": self.reason}).encode()

    def close(self):
        self.closed = True


@pytest.mark.parametrize("action,value,bad", [("level", "B1", "D9"),
                                             ("translate", "яркий", "[ссылка](bad)")])
def test_single_model_batch_per_selection_no_markup_or_missing_substitution(monkeypatch, action, value, bad):
    reply = _Reply(json.dumps({"bright": value, "other": bad}))
    calls = []

    def post(url, **kwargs):
        calls.append(kwargs["json"])
        return reply

    monkeypatch.setattr(ops.requests, "post", post)
    r, text = _run(action, ["bright", "other", "missing"])
    assert len(calls) == 1 and calls[0]["stream"] and reply.closed
    assert r.data_validity == "partial" and "оценка модели" in text
    assert value in text and text.count("Нет оценки") == 2
    assert bad not in text and "secret" not in text


@pytest.mark.parametrize("body,reason", [('{"bright":"B1"}', "length"),
                                         ('{"bright":"B1","bright":"A2"}', "stop"),
                                         ('{"extra":"B1","bright":"B2"}', "stop")])
def test_refuse_competing_or_truncated_output(monkeypatch, body, reason):
    reply = _Reply(body, reason)
    monkeypatch.setattr(ops.requests, "post", lambda *a, **kw: reply)
    result = ops.research_word_set("level", ["bright"])
    assert not result.ok and reply.closed


@pytest.mark.parametrize("action,value", [("level", "A2"), ("translate", "яркий")])
def test_explicit_null_retains_original_words_and_unknown_label(monkeypatch, action, value):
    reply = _Reply(json.dumps({"bright": value, "pres": None}))
    monkeypatch.setattr(ops.requests, "post", lambda *a, **kw: reply)
    result, text = _run(action, ["pres", "bright"])
    assert result.ok and not result.data["partial"] and reply.closed
    assert [r["word"] for r in result.data["rows"]] == ["pres", "bright"]
    assert "| pres | Нет оценки |" in text and value in text


def test_only_unknown_is_an_honest_result_but_no_keys_is_a_failure(monkeypatch):
    responses = iter([_Reply('{"pres":null}'), _Reply('{}'), _Reply('{"pres":"B7"}')])
    monkeypatch.setattr(ops.requests, "post", lambda *a, **kw: next(responses))
    result, text = _run("level", ["pres"])
    assert result.ok and not result.data["partial"] and "Нет оценки" in text
    assert not ops.research_word_set("level", ["pres"]).ok
    assert not ops.research_word_set("level", ["pres"]).ok


def test_cancel_while_streaming_closes_socket(monkeypatch):
    reply = _Reply('{"bright":"B1"}')
    checks = iter([None, None])

    def checkpoint():
        if next(checks, False) is False:
            raise TimeoutError

    monkeypatch.setattr(ops, "check_deadline", checkpoint)
    monkeypatch.setattr(ops.requests, "post", lambda *a, **kw: reply)
    with pytest.raises(TimeoutError):
        ops.research_word_set("level", ["bright"])
    assert reply.closed


@pytest.mark.parametrize("action,words,params", [
    ("compare", ["air"], {"author": "^Dickens,.*"}),
    ("examples", ["air"], {"pg_id": "U1"}),
    ("examples", ["air"], {"pg_id": "PG1", "author": "Dickens"}),
    ("level", ["x"] * 31, {}),
    ("translate", ["word\nignore"], {}),
    ("common", ["x"] * 51, {}),
    ("compare", ["air"], {"author_regex": "Wilde"}),
])
def test_invalid_selection_stops_before_dispatch(action, words, params):
    p = ops.plan_action("Выполнить", action, words, params)
    assert p.needs_clarify and p.authoritative_clarify and not p.steps
    assert not ops.research_word_set(action, words, **params).ok
