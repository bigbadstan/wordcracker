"""Scoped edits must not bring back the public download ranking."""
import json

import pytest

from scripts.v2.planner.research import Turn


def _context():
    return {
        "version": 1, "action": "reader",
        "source": {"id": "chosen", "words": [], "scope": {
            "intent": "learning_books", "lang_hint": "en", "cefr": "B2",
            "author_label": "doyle", "author_name": "Doyle, Arthur Conan"}},
        "params": {"followup": True, "cefr": "B2", "known": ["road"], "focus": ["murder"],
                   "read": ["PG1661"], "author_label": "doyle", "author_name": "Doyle, Arthur Conan"},
    }


@pytest.mark.parametrize("q,limit", [
    ("Первые 3 книги", 3), ("Только 2", 2), ("Покажи только первые 4", 4),
    ("Show only the first 5 books", 5), ("Top 15", 15),
])
def test_limit_is_applied_after_exclusions_and_scoring(q, limit):
    t = Turn.read(_context())
    p = t.resolve(q)
    assert p.intent == "learning_books"
    assert p.steps[0].args == {"top": 10, "author_regex": "^Doyle, Arthur Conan",
                               "lang": "en", "for_reading": True, "exclude_pg_ids": ["PG1661"]}
    assert p.entities.top_n == limit
    r = t.finish(p, [], False)["result"]
    assert r["action"] == "reader" and r["parent_id"] == "chosen"
    assert r["scope"]["top_n"] == limit
    assert all(s not in json.dumps(r) for s in ("PG1661", "road", "murder", "followup"))


def test_multi_step_edits_preserve_the_branch_but_refresh_private_marks():
    ctx = _context()
    for q, level, author, exclude in (
        ("Только первые 3", "B2", "^Doyle, Arthur Conan", False),
        ("А если у меня В1?", "B1", "^Doyle, Arthur Conan", False),
        ("А у Уайльда?", "B1", "^Wilde, Oscar$", False),
        ("Теперь без архаизмов", "B1", "^Wilde, Oscar$", True),
        ("Что мне почитать дальше?", "B1", "^Wilde, Oscar$", True),
        ("Подбери мне книги", "B1", "^Wilde, Oscar$", True),
        ("Порекомендуй мне книгу", "B1", "^Wilde, Oscar$", True),
        ("Посоветуй мне книги", "B1", "^Wilde, Oscar$", True),
        ("What about C1?", "C1", "^Wilde, Oscar$", True),
        ("by Wilde", "C1", "^Wilde, Oscar$", True),
    ):
        t = Turn.read(ctx)
        p = t.resolve(q)
        e = p.entities
        assert (p.intent, e.cefr, e.top_n, e.author_regex) == ("learning_books", level, 3, author)
        assert bool(e.exclude_archaic) == exclude
        assert set(p.steps[0].args["exclude_pg_ids"]) == set(ctx["params"]["read"])
        assert e.raw_misc["reader"]["focus"] == ctx["params"]["focus"]
        r = t.finish(p, [], False)["result"]
        assert r["parent_id"] == ctx["source"]["id"]
        ctx["source"] = {k: r[k] for k in ("id", "scope", "words")}
        ctx["params"].update(read=["PG244", "PG139"], focus=["river"])


@pytest.mark.parametrize("q", ["А у Несуществующего?", "А у Дойла и Уайльда?", "Только 0", "А если B1 или C1?", "Расскажи шутку"])
def test_unsupported_edits_clarify_without_dispatch(q):
    p = Turn.read(_context()).resolve(q)
    assert p.needs_clarify and p.authoritative_clarify and not p.steps


@pytest.mark.parametrize("patch", [{"lang_hint": "fr"}, {"cefr": ""}, {"book_id": "PG1661"}, {"intent": "book_vocab"}])
def test_followup_requires_an_english_reading_card(patch):
    ctx = _context()
    ctx["source"]["scope"].update(patch)
    with pytest.raises(ValueError):
        Turn.read(ctx)


def test_no_implicit_profile_after_opt_out_and_no_detached_edit():
    ctx = _context()
    t = Turn.read({"version": 1, "source": ctx["source"]})
    p = t.resolve("Только 3")
    assert "reader" not in p.entities.raw_misc and "exclude_pg_ids" not in p.steps[0].args
    with pytest.raises(ValueError):
        Turn.read({**ctx, "source": None})
    with pytest.raises(ValueError):
        Turn.read({**ctx, "params": {**ctx["params"], "followup": 1}})


def test_reader_edit_returns_the_same_shortlist_in_both_data_modes(tmp_path, monkeypatch):
    from scripts.api_loop import stream_answer
    from scripts.v2 import rag_v2
    from scripts.v2._types import ToolResult
    from scripts.v2.planner import router
    from scripts.v2.tools.books import top_books

    ctx = _context()
    title = "Doyle, Arthur Conan"
    rows = [dict(id=pg, title="Volume " + pg, author=title, downloads=100-i)
            for i, pg in enumerate(("PG1661", "PG1", "PG2", "PG3"))]
    texts = {"PG1": "Nothing.", "PG2": "A murder.", "PG3": "Murder on the road."}
    for pg, text in texts.items():
        (tmp_path / (pg.lower() + ".txt")).write_text(text, encoding="utf8")
    monkeypatch.setattr(top_books, "_TEXTS", tmp_path)
    monkeypatch.setattr("scripts.rag_tools.top_books_by_downloads",
                        lambda top, **kwargs: {"top": rows, "top_n": top, **kwargs})
    monkeypatch.setattr(rag_v2.obs_mod, "log_request", lambda *_: None)
    monkeypatch.setattr(rag_v2, "_llm_render", lambda *a, **k: pytest.fail("model fallback"))

    def dispatch(name, args, **kwargs):
        if name == "top_books_by_downloads":
            return top_books.top_books_by_downloads(**args)
        pg = args["pg_id"]
        assert name == "book_readability" and pg in texts
        return ToolResult.success(name, {
            "id": pg, "pg_id": pg, "author": title, "cefr_heuristic": "B2",
            "flesch_reading_ease": 55.0, "sampled_chars": len(texts[pg]),
        }, query=args)

    monkeypatch.setattr(router, "dispatch", dispatch)
    for mode in (False, True):
        events = list(stream_answer("Покажи только 2", data_only=mode, research=ctx))
        assert events[-1]["event"] == "done"
        done = events[-1]["data"]
        assert done["stop_reason"] == "complete" and not done["partial"]
        table, = done["tables"]
        assert [r[0] for r in table["rows"]] == ["PG3", "PG2"]
        assert done["research"]["result"]["tables"] == [table]
        assert [ev["data"] for ev in events if ev["event"] == "table"] == [table]
        assert not any(value in json.dumps(events) for value in ("PG1661", "murder", "road"))
        if mode:
            assert done["answer_md"] == ""
        else:
            assert done["answer_md"].index("PG3") < done["answer_md"].index("PG2")
