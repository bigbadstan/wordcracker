"""Private reading suggestions use edition-specific corpus evidence only."""
import json
import re
from dataclasses import asdict
from unittest.mock import patch

import pandas as pd
import pytest

from scripts.v2 import cache, rag_v2
from scripts.v2._types import ToolResult
from scripts.v2.evidence_render import render_evidence
from scripts.v2.planner import plan, router
from scripts.v2.planner.entities import Entities
from scripts.v2.reader_evidence import reader_table
from scripts.v2.tools.books import top_books


AUTHOR = "Doyle, Arthur Conan"
TARGET = "^" + AUTHOR


def _plan(*, read=(), known=(), focus=(), level="B2", **kwargs):
    profile = {"read": list(read), "known": list(known), "focus": list(focus)}
    return plan.build("learning_books", Entities(cefr=level, raw_misc={"reader": profile}, **kwargs))


def _book(i, name=None, author=AUTHOR):
    return {"id": f"PG{i}", "title": name or f"Volume {i}", "author": author, "downloads": 400 - i}


def _source(p, rows):
    args = p.steps[0].args
    data = {"top": rows, "top_n": 10, "lang": "en", "author_regex": args.get("author_regex")}
    return ToolResult.success(p.steps[0].tool, data, query={k: v for k, v in args.items() if k != "exclude_pg_ids"})


def _score(i, text, band="B2", ease=55.2):
    pg = f"PG{i}"
    return ToolResult.success("book_readability", {
        "id": pg, "pg_id": pg, "author": AUTHOR, "sampled_chars": len(text),
        "words": len(re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", text)),
        "cefr_heuristic": band, "flesch_reading_ease": ease,
    }, query={"pg_id": pg, "sample_chars": 200000})


def _render(p, results, q="Что мне почитать?"):
    with patch.object(rag_v2, "_llm_render", side_effect=AssertionError("private profile")):
        text, meta = rag_v2._dispatch_render(q, p, results, model="", ollama_host="")
    assert meta["deterministic"]
    final, _, numbers, _, _ = rag_v2._review_render(text, results, p.intent, "", meta)
    assert not numbers.mismatches and final == text
    return text


@pytest.mark.parametrize("country", [None, "GB"])
def test_exclude_one_hundred_before_ranking_and_inject_only_unread_editions(tmp_path, monkeypatch, country):
    monkeypatch.setattr(top_books, "_TEXTS", tmp_path)
    books = [dict(_book(i), language="['en']") for i in range(1, 112)]
    books.append(dict(_book(112, author="Wilde, Oscar"), language="['en']", downloads=500))
    monkeypatch.setattr("scripts.rag_tools._metadata_df", lambda: pd.DataFrame(books))
    monkeypatch.setattr("scripts.rag_tools._authors_geo_df",
                        lambda: pd.DataFrame([{"author": AUTHOR, "country_code": "GB"}]))
    for i in range(1, 113):
        (tmp_path / f"pg{i}.txt").write_text("Complete sample.", encoding="utf8")
    read = [f"PG{i}" for i in range(1, 101)]
    p = _plan(read=read, country=country, author_regex=TARGET, focus=["secretstudy"], known=["secretknown"])
    assert len(p.steps) == 11
    fn = getattr(top_books, p.steps[0].tool)
    calls = []

    def run(name, args, **kwargs):
        calls.append([name, args])
        if name == p.steps[0].tool:
            return fn(**args)
        return _score(int(args["pg_id"][2:]), "Complete sample.")

    with patch.object(router, "dispatch", side_effect=run):
        rr = router.execute(p)
    assert [args["pg_id"] for _, args in calls[1:]] == [f"PG{i}" for i in range(101, 111)]
    text = _render(rr.plan, rr.results)
    assert "| PG101 |" in text and "| PG111 |" not in text
    assert "Персональная подборка" in text and "0 / 1" in text
    data = json.dumps([calls, [asdict(s) for s in rr.plan.steps], rr.plan.render_notes,
                       [r.to_dict() for r in rr.results], text])
    assert "secretstudy" not in data and "secretknown" not in data
    assert "exclude_pg_ids" not in rr.results[0].query


def test_coverage_uses_only_the_scored_sample_and_never_contaminates_cached_rows(tmp_path, monkeypatch):
    monkeypatch.setattr(top_books, "_TEXTS", tmp_path)
    samples = ["Focus focus FOCUS! Unfamiliar.", "A second FOCUS and known.",
               "Focus known second Café John's first-hand.", "No words from the list."]
    for i, text in enumerate(samples, 1):
        (tmp_path / f"pg{i}.txt").write_text(
            "Café known *** START OF THE PROJECT GUTENBERG EBOOK ***" + text +
            "*** END OF THE PROJECT GUTENBERG EBOOK *** second known", encoding="utf8")
    a = _plan(focus=["focus", "second", "first", "café", "john’s"], known=["known", "familiar"])
    rows = [_book(1, "Earliest"), _book(2, "Best"), _book(3, "Hard"), _book(4, "Outside")]
    results = [_source(a, rows), _score(4, samples[3]), _score(2, samples[1], ease=51),
               _score(3, samples[2], "C1", 43), _score(1, samples[0], ease=59)]
    frozen = [r.to_dict() for r in results]
    first = _render(a, results)
    assert "Начните с **Best**" in first
    assert "| PG2 | Best | Doyle, Arthur Conan | B2 | 51 | 2 / 5 | 1 / 2 |" in first
    assert "| 59 | 1 / 5 | 0 / 2 |" in first
    assert "| 43 | 4 / 5 | 1 / 2 | Сложнее |" in first
    assert "| 55.2 | 0 / 5 | 0 / 2 |" in first
    assert "Это не проверка знания слов" in first
    b = _plan(focus=["unfamiliar"], known=["second"])
    assert b.steps == a.steps
    replay = [cache._from_payload(r.to_dict(), tool=r.tool, stale=False) for r in results]
    second = _render(b, replay, "What should I read?")
    assert "Start with **Earliest**" in second
    assert [r.to_dict() for r in results] == frozen
    assert _render(a, results) == first


def test_focus_then_known_then_flesch_and_front_sample_boundary(tmp_path, monkeypatch):
    monkeypatch.setattr(top_books, "_TEXTS", tmp_path)
    text = ["target only", "target and familiar", "familiar " + "x" * 199_991]
    for i, fragment in enumerate(text, 1):
        (tmp_path / f"pg{i}.txt").write_text(fragment + (" target" if i == 3 else ""), encoding="utf8")
    p = _plan(focus=["target"], known=["familiar"])
    results = [_source(p, [_book(i) for i in range(1, 4)]),
               _score(1, text[0], ease=59), _score(2, text[1], ease=51), _score(3, text[2], ease=58)]
    out = _render(p, results)
    assert out.index("PG2") < out.index("PG1") < out.index("PG3")
    assert "| 58 | 0 / 1 | 1 / 1 |" in out


@pytest.mark.parametrize("band,ease,phrase", [
    ("B1-B2", 63, "пограничный"), ("B1", 71, "более лёгкого"), ("C1", 41, "сложнее"),
])
def test_absent_exact_levels_and_absent_text_are_disclosed(tmp_path, monkeypatch, band, ease, phrase):
    monkeypatch.setattr(top_books, "_TEXTS", tmp_path)
    p = _plan(focus=["invisible"])
    out = _render(p, [_source(p, [_book(1)]), _score(1, "Unavailable", band, ease)])
    assert phrase in out and "Начните" not in out and "0 / 1" not in out
    assert "Прочерк" in out and "invisible" not in out


def test_empty_unread_unknown_and_conflicting_rows_fail_closed():
    p = _plan(read=["PG1"])
    assert "вне списка прочитанных" in _render(p, [_source(p, [])])
    assert "Нет надёжных оценок" in _render(p, [_source(p, [_book(2)])])
    assert "Рекомендаций нет" in render_evidence(p, [], question="Что мне почитать?")
    score = _score(2, "Sample")
    score.data["author"] = "Doyle, Richard"
    assert "Нет оценки" in _render(p, [_source(p, [_book(2)]), score])
    for row in (_book(1, "Already read"), dict(_book(2, "Bad ID"), id="../PG2")):
        out = _render(p, [_source(p, [row]), _score(2, "Sample")])
        assert "Рекомендаций нет" in out and row["title"] not in out
        assert reader_table(p, [_source(p, [row])]) is None


@pytest.mark.parametrize("first", ["table", "answer"])
def test_clickable_table_and_answer_share_one_verified_ranking(first, tmp_path, monkeypatch):
    from scripts.v2 import reader_evidence
    monkeypatch.setattr(top_books, "_TEXTS", tmp_path)
    p = _plan(focus=["candlestick"])
    a, b = "Plain", "The candlestick."
    (tmp_path / "pg1.txt").write_text(a, encoding="utf8")
    (tmp_path / "pg2.txt").write_text(b, encoding="utf8")
    rows = [_book(i) for i in range(1, 4)]
    results = [_source(p, rows), _score(2, b), _score(1, a)]
    with patch.object(reader_evidence, "_sample_hits", wraps=reader_evidence._sample_hits) as count:
        if first == "table":
            assert reader_table(p, results)
        answer = _render(p, results)
        table = reader_table(p, results)
        assert count.call_count == 2
    assert answer.index("PG2") < answer.index("PG1") < answer.index("PG3")
    assert table["tool"] == "reader_books" and table["col_meta"]["title"]["id_col"] == "pg_id"
    assert table["columns"] == ["pg_id", "title", "author", "cefr", "flesch", "focus_hits", "known_hits", "fit"]
    assert table["rows"] == [
        ["PG2", "Volume 2", AUTHOR, "B2", 55.2, 1, None, "exact"],
        ["PG1", "Volume 1", AUTHOR, "B2", 55.2, 0, None, "exact"],
        ["PG3", "Volume 3", AUTHOR, None, None, None, None, "unrated"],
    ]
    assert "candlestick" not in json.dumps(table)
    table["rows"].clear()
    assert len(reader_table(p, results)["rows"]) == 3
    results[0].query["lang"] = "fr"
    assert reader_table(p, results) is None
    assert reader_table(_plan(), []) is None


def test_full_lists_stay_local_and_numeric_counts_survive_audit(tmp_path, monkeypatch):
    monkeypatch.setattr(top_books, "_TEXTS", tmp_path)
    words = ["term" + chr(97 + i // 26) + chr(97 + i % 26) for i in range(230)]
    text = " ".join(words)
    (tmp_path / "pg1.txt").write_text(text, encoding="utf8")
    p = _plan(known=words[30:], focus=words[:30])
    score = _score(1, text)
    results = [_source(p, [_book(1)]), score]
    answer = _render(p, results)
    assert "30 из 30" in answer and "200 из 200" in answer
    assert not any(w in answer for w in words)
    score.data["words"] += 1
    changed = _render(p, results)
    assert "Прочерк" in changed and "30 / 30" not in changed


@pytest.mark.parametrize("ids", ["PG1", ["PG0"], ["../PG22"], [None], ["PG1"] * 101])
def test_invalid_exclusions_never_reach_catalogue(ids):
    for fn, args in [(top_books.top_books_by_country, {"country": "GB"}),
                     (top_books.top_books_by_downloads, {})]:
        r = fn(for_reading=True, exclude_pg_ids=ids, **args)
        assert not r.ok and r.error.type == "invalid_args"
        assert not fn(exclude_pg_ids=["PG1"], **args).ok


def test_private_inputs_absent_from_transports_and_request_logs(tmp_path, monkeypatch):
    monkeypatch.setattr(top_books, "_TEXTS", tmp_path)
    sample = "The vanishing light of a candlestick."
    (tmp_path / "pg1.txt").write_text(sample, encoding="utf8")
    ctx = {"version": 1, "action": "reader", "params": {
        "cefr": "B2", "known": ["candlestick"], "read": ["PG47621"], "focus": ["vanishing"],
        "author_name": AUTHOR, "author_label": "дойл",
    }}

    def ranked(top, **kwargs):
        return {"top_n": top, "top": [_book(47621, "Priorbook"), _book(1, "Currentbook")], **kwargs}

    def run(name, args, **kwargs):
        if name == "top_books_by_downloads":
            return top_books.top_books_by_downloads(**args)
        assert name == "book_readability" and args == {"pg_id": "PG1"}
        return _score(1, sample)

    monkeypatch.setattr(router, "dispatch", run)
    monkeypatch.setattr("scripts.rag_tools.top_books_by_downloads", ranked)
    with patch.object(rag_v2.obs_mod, "log_request") as log, \
            patch.object(rag_v2, "_llm_render", side_effect=AssertionError("model render")), \
            patch.object(rag_v2.critic_mod, "review", side_effect=AssertionError("critic")):
        sync = rag_v2.ask("Моя подборка", research=ctx)
        events = list(rag_v2.ask_stream("Моя подборка", research=ctx))
    assert "Currentbook" in sync["answer"] and events[-1]["event"] == "done"
    table, = sync["research"]["result"]["tables"]
    assert table["tool"] == "reader_books" and table["rows"][0][5:] == [1, 1, "exact"]
    assert events[-1]["research"]["result"]["tables"] == [table]
    public = json.dumps([sync, events, log.call_args_list], default=str)
    assert all(value not in public for value in (
        "candlestick", "vanishing", "PG47621", "Priorbook", "exclude_pg_ids"))
