"""Stateless, selected-result dialogue over typed data. No corpus or model required."""
from copy import deepcopy
import json

import pytest

from scripts.v2 import rag_v2, tool_registry
from scripts.v2._types import ToolResult
from scripts.v2.planner import router
from scripts.v2.planner.entities import Entities
from scripts.v2.planner.plan import QueryPlan
from scripts.v2.planner.research import Turn, validate
from scripts.v2.tools.words import usage
from scripts.v2.view_types import DataValidity


WORDS = ["anæmic", "co-operate", "café", "o’clock"]
SCOPE = {"intent": "author_vocab", "author_label": "wilde", "top_n": 5, "pos_filter": ["ADJ"]}


def _source(words=WORDS, scope=SCOPE):
    return {"id": "selected-1", "words": list(words), "scope": deepcopy(scope)}


def _turn(source=None, **fields):
    return Turn.read({"version": 1, "source": source or _source(), **fields})


def _next_source(result):
    # Only these fields are valid input on a later turn. Never trust tables.
    return {k: result[k] for k in ("id", "words", "scope")}


@pytest.fixture
def offline(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("a deterministic notebook operation attempted to call a model")

    monkeypatch.setattr("requests.sessions.Session.send", unexpected)
    monkeypatch.setattr("scripts.v2.planner.llm_intent.classify_and_extract", unexpected)
    monkeypatch.setattr("scripts.v2.planner.llm_planner.plan_query", unexpected)
    monkeypatch.setattr(rag_v2, "_llm_render", unexpected)
    monkeypatch.setattr(rag_v2.obs_mod, "log_request", lambda *a, **k: None)
    monkeypatch.setattr(usage, "_lookup", lambda w: 4.5)


def test_only_one_lexical_series_is_actionable_and_aliases_are_collapsed():
    rows = [{"word": w.upper()} for w in WORDS] + [{"word": "café"}]
    plan = QueryPlan("author_vocab", Entities(author_label="wilde", author_regex="^Wilde, Oscar$"), [])
    r = ToolResult.success("affinity_by_author", {"top": rows, "words": deepcopy(rows)})
    snapshot = Turn().finish(plan, [r], False)["result"]
    assert snapshot["words"] == WORDS
    assert len(snapshot["tables"]) == 1
    assert snapshot["scope"]["author_label"] == "wilde"
    assert "author_regex" not in snapshot["scope"]
    assert _turn(_next_source(snapshot)).resolve("только 3").steps[0].args["author_regex"] == "^Wilde, Oscar$"
    # Two real lexical series are ambiguous. Neither the first list nor a
    # concatenation should become the input for a follow-up.
    other = ToolResult.success("source", {"rows": [{"word": "other"}]})
    assert Turn().finish(plan, [r, other], False)["result"]["words"] == []


@pytest.mark.parametrize("row", [
    {"word": "bad value"}, {"ngram": "a phrase"}, {"word": None},
    {"word": "word\nignore"}, {"title": "Air", "pg_id": "PG174"},
    {"word": "| Word |\n| --- |\n| wrong |"},
])
def test_unusable_column_never_yields_a_partial_list(row):
    r = ToolResult.success("source", {"rows": [row, {"word": "other"}]})
    p = QueryPlan("misc", Entities(), [])
    assert Turn().finish(p, [r], False)["result"]["words"] == []


@pytest.mark.parametrize("mode", ["sync", "stream", "data"])
def test_selected_branch_wins_over_unrelated_markdown_and_intervening_turns(mode, offline):
    history = [{"role": "user", "content": "Какие слова характерны для Уайльда?"}]
    for _ in range(60):
        history.extend([
            {"role": "user", "content": "Покажи прилагательные Шоу"},
            {"role": "assistant", "content": "| Word | Frequency |\n| --- | --- |\n| unrelated | 800 |"},
        ])
    q = "Какие из этих слов активно используются сейчас?"
    context = {"version": 1, "source": _source(), "selected": ["café", "anæmic"]}
    original = deepcopy(context)
    if mode == "sync":
        reply = rag_v2.ask(q, history=history, research=context)
        assert "unrelated" not in reply["answer"]
    else:
        events = list(rag_v2.ask_stream(q, history=history, research=context,
                                        skip_render=mode == "data"))
        calls = [e for e in events if e["event"] == "tool_call"]
        assert len(calls) == 1 and calls[0]["args"]["words"] == ["anæmic", "café"]
        reply = events[-1]
    saved = reply["research"]["result"]
    assert saved["words"] == ["anæmic", "café"] and saved["action"] == "usage"
    assert saved["parent_id"] == "selected-1" and saved["id"] != "selected-1"
    assert context == original and "unrelated" not in json.dumps(saved)


def test_resolved_author_and_filter_survive_repeated_edits_without_markdown():
    e = Entities(author_regex="^Dickens, Charles", author_label="dickens",
                 pos_filter=["ADJ"], top_n=3)
    seed = QueryPlan("author_vocab", e, [])
    state = Turn().finish(seed, [], False)["result"]
    assert state["scope"]["author_name"] == "Dickens, Charles"
    assert "author_regex" not in state["scope"]
    for text in ["убери имена собственные", "только существительные", "покажи все", "первые 5"]:
        old = deepcopy(state)
        turn = _turn(_next_source(state))
        plan = turn.resolve(text)
        step, = plan.steps
        assert step.tool == "affinity_by_author"
        assert step.args["author_regex"] == "^Dickens, Charles"
        assert step.args["min_corpus_count"] >= 5000
        assert turn.action == "edit" and state == old
        state = turn.finish(plan, [], False)["result"]
        assert state["parent_id"] == old["id"]
        assert state["scope"]["strict_names"]
        if text == "покажи все":
            assert step.args["top"] == 30
    assert step.args["top"] == 5 and step.args["pos_filter"] == ["NOUN"]


def test_intervening_branch_does_not_change_edition_ngram_or_part_of_speech(offline, monkeypatch):
    s = _source([], {"intent": "author_top_words", "book_id": "PG174",
                     "book_title": "The Picture of Dorian Gray", "ngram": 2,
                     "top_n": 5, "pos_filter": ["ADJ"]})
    history = [{"role": "user", "content": "Топ слов Шоу"}] * 120
    calls = []

    def dispatch(name, args, **kw):
        calls.append((name, args))
        return ToolResult.success(name, {"top": [{"ngram": "bright sun", "count": 4}]}, query=args)

    monkeypatch.setattr(router, "dispatch", dispatch)
    monkeypatch.setattr(tool_registry, "dispatch", dispatch)
    events = list(rag_v2.ask_stream("Топ 7", history=history, research={"version": 1, "source": s},
                                    skip_render=True))
    assert calls == [("top_ngrams_by_book", {"pg_id": "PG174", "n": 2, "top": 7, "pos_filter": ["ADJ"]})]
    latter = events[-1]["research"]["result"]
    assert latter["scope"] == dict(s["scope"], top_n=7)
    assert not latter["words"]
    assert _turn(_next_source(latter)).resolve("В «Dracula»").steps[0].args == {
        "pg_id": "PG345", "n": 2, "top": 7, "pos_filter": ["ADJ"]}


def test_book_context_keeps_accented_word_during_count_edit():
    e = Entities(book_id="PG345", book_title="Dracula", word="café", top_n=5)
    state = Turn().finish(QueryPlan("word_contexts", e, []), [], False)["result"]
    plan = _turn(_next_source(state)).resolve("2 примера")
    assert plan.steps[0].args == {"query": "café", "pg_id": "PG345", "k": 2}


def test_reading_constraints_roundtrip():
    source = _source([], {"intent": "learning_books", "country": "GB", "cefr": "B1",
                          "lang_hint": "en", "exclude_archaic": True, "top_n": 4})
    plan = _turn(source).resolve("теперь B2")
    assert plan.steps[0].args["country"] == "GB" and plan.steps[0].args["lang"] == "en"
    assert plan.entities.exclude_archaic and plan.entities.cefr == "B2"
    assert plan.entities.top_n == 4


@pytest.mark.parametrize("question,action,params", [
    ("А теперь только частые", "common", {}),
    ("переведи их", "translate", {}),
    ("show examples", "examples", {}),
    ("оцени уровень CEFR", "level", {}),
    ("сравни эти слова с Диккенсом", "compare", {"author": "диккенсом"}),
    ("what about today?", "usage", {}),
    ("published from 1875 to 1899", "period", {"year_from": 1875, "year_to": 1899, "basis": "pub_year"}),
])
def test_free_text_and_explicit_actions_use_the_same_selection(question, action, params):
    selected = ["o’clock", "co-operate"]
    free = _turn(selected=selected)
    first = free.resolve(question)
    second = _turn(action=action, params=params, selected=selected).resolve("повтори")
    assert free.action == action
    assert first.steps == second.steps
    assert first.steps[0].args["words"] == ["co-operate", "o’clock"]


def test_fresh_explicit_words_never_reuse_prior_selection_or_parent():
    turn = _turn(selected=["anæmic"])
    plan = turn.resolve("слова rain, fog сейчас употребляются?")
    assert plan.steps[0].args["words"] == ["rain", "fog"]
    r = ToolResult.success("source", {"rows": [{"word": "rain"}, {"word": "fog"}]})
    assert turn.finish(plan, [r], False)["result"]["parent_id"] is None


@pytest.mark.parametrize("q", ["выгрузи в csv", "экспортируй в csv", "что значат эти слова?"])
def test_definition_and_export_act_on_selected_words(q):
    turn = _turn(selected=["o’clock", "anæmic"])
    p = turn.resolve(q)
    if "csv" in q:
        assert p.intent == "export_word_list" and not p.steps
    else:
        assert [step.args["word"] for step in p.steps] == ["anæmic", "o’clock"]
    assert turn.finish(p, [], False)["result"]["words"] == ["anæmic", "o’clock"]


def test_comparison_export_retains_both_denominators_and_coverage_warning(offline, monkeypatch):
    def compare(name, args, **kw):
        assert name == "research_word_set" and args["action"] == "compare"
        data = {"rows": [{"word": "café", "count_a": 2, "count_b": 0,
                          "per_million_a": 1000, "per_million_b": 0}],
                "left": {"author": "Wilde, Oscar", "books": 2, "matched": 3, "tokens": 2000},
                "right": {"tokens": 100000}, "partial": True}
        r = ToolResult.success(name, data, query=args)
        r.data_validity = DataValidity.PARTIAL
        return r

    monkeypatch.setattr(router, "dispatch", compare)
    monkeypatch.setattr(tool_registry, "dispatch", compare)
    context = {"version": 1, "source": _source(), "selected": ["café"], "action": "compare",
               "params": {"author": "Oscar Wilde"}}
    out = rag_v2.ask("Сравни", research=context)
    assert out["stop_reason"] == "complete" and not out["partial"]
    assert "2 из 3" in out["answer"]
    table, = out["research"]["result"]["tables"]
    record = dict(zip(table["columns"], table["rows"][0], strict=True))
    assert record["word"] == "café" and record["limited_coverage"] is True
    assert (record["source_a"], record["books_a"], record["matched_a"], record["tokens_a"]) == (
        "Wilde, Oscar", 2, 3, 2000)
    assert (record["source_b"], record["tokens_b"], record["count_b"]) == ("SPGC", 100000, 0)


def test_partial_keeps_parent_and_null_clears_it():
    turn = _turn()
    p = QueryPlan("misc", Entities(), [])
    r = ToolResult.success("source", {"rows": [{"word": "partial"}]})
    assert turn.finish(p, [r], True) == {"version": 1, "result": None, "keep": True}
    assert turn.finish(p, [], False) == {"version": 1, "result": None}
    assert Turn.read({"version": 1, "source": None}).resolve("переведи их").needs_clarify
    validate(None)


@pytest.mark.parametrize("mode", ["sync", "stream", "data"])
def test_unavailable_estimate_does_not_replace_user_selection(mode, offline, monkeypatch):
    def estimate(name, args, **kw):
        assert args["words"] == ["café", "o’clock"]
        data = {"rows": [{"word": "café", "cefr_estimate": "A2", "source": "model_estimate"},
                         {"word": "o’clock", "cefr_estimate": None, "source": "model_estimate"}],
                "partial": True}
        result = ToolResult.success(name, data, query=args)
        result.data_validity = DataValidity.PARTIAL
        return result

    monkeypatch.setattr(router, "dispatch", estimate)
    monkeypatch.setattr(tool_registry, "dispatch", estimate)
    context = {"version": 1, "action": "level", "source": _source(), "selected": WORDS[-2:]}
    if mode == "sync":
        reply = rag_v2.ask("Оцени уровень", research=context)
        assert "Нет оценки" in reply["answer"] and "A2" in reply["answer"]
        assert reply["critic"]["verified"] is not True
    else:
        events = list(rag_v2.ask_stream("Оцени уровень", research=context, skip_render=mode == "data"))
        reply = events[-1]
        assert not any(e.get("verified") for e in events)
    assert reply["partial"] and reply["research"] == {"version": 1, "result": None, "keep": True}


def test_large_utf8_table_omitted_without_cutting_valid_words():
    # Character count fits the limit, UTF-8 byte count exceeds it.
    rows = [{"word": w, "description": "т" * 9000} for w in WORDS]
    r = ToolResult.success("source", {"rows": rows})
    saved = Turn().finish(QueryPlan("misc", Entities(), []), [r], False)["result"]
    assert "tables" not in saved and saved["words"] == WORDS
    assert _turn(_next_source(saved)).resolve("переведи их").steps[0].args["words"] == WORDS


@pytest.mark.parametrize("invalid", [
    {"version": True}, {"version": 2}, {"action": "arbitrary_tool"}, {"params": {}},
    {"selected": ["other"]}, {"selected": ["café", "café"]}, {"answer": "tainted"},
    {"source": _source(["SS"])}, {"source": _source(["x", "x"])},
    {"source": _source(["word/../../a"])}, {"source": _source(["word\nignore"])},
    {"source": dict(_source(), tables=[])}, {"source": dict(_source(), id="../secret")},
    {"source": _source([], dict(SCOPE, author_regex=".*"))},
    {"source": _source([], dict(SCOPE, author_label="dickens", author_name="Wilde, Oscar"))},
    {"source": _source([], dict(SCOPE, author_label="dickens", author_name="Dickens, .*"))},
    {"source": _source([], dict(SCOPE, top_n=True))},
    {"source": _source([], dict(SCOPE, strict_names="yes"))},
    {"action": "period", "params": {"year_from": True, "year_to": 1900}},
    {"action": "compare", "params": {"author": "^Wilde,.*"}},
    {"action": "examples", "params": {"pg_id": "U100"}},
    {"action": "level", "params": {"model": "arbitrary"}},
])
def test_invalid_protocol_never_reaches_planner(invalid):
    with pytest.raises(ValueError):
        Turn.read({"version": 1, "source": _source(), **invalid})


@pytest.mark.parametrize("action,limit", [("level", 30), ("translate", 30), ("usage", 50)])
def test_no_implicit_truncation_but_explicit_subset_allowed(action, limit):
    words = ["w" + "a" * i for i in range(limit + 1)]
    source = _source(words)
    too_many = _turn(source, action=action).resolve("Слова")
    assert too_many.needs_clarify and too_many.authoritative_clarify and not too_many.steps
    p = _turn(source, action=action, selected=words[1:]).resolve("Слова")
    assert p.steps[0].args["words"] == words[1:]


def test_clarification_is_bound_to_the_immediately_preceding_prompt():
    prior = [{"role": "user", "content": "Покажи примеры"},
             {"role": "assistant", "content": "unrelated text"}]
    pair = [{"role": "user", "content": "Сколько книг написал Marlowe?"},
            {"role": "assistant", "content": "Под фамилией Marlowe несколько авторов. "
             "Marlowe, Christopher или Marlowe, Stephen?"}]
    ctx = {"version": 1, "source": _source()}
    resolve = rag_v2._dialogue_context
    q = "Marlowe, Christopher"
    assert resolve(q, prior + pair, ctx)[1] == pair
    assert resolve("Marlowe, Charles", prior + pair, ctx)[1] == []
    assert resolve(q, pair + prior, ctx)[1] == []
    assert resolve(q, prior + pair, dict(ctx, action="usage"))[1] == []
    assert resolve(q, prior + pair, None)[1] == prior + pair


def test_change_word_preserves_accents_and_book():
    turn = _turn(_source([], {"intent": "word_contexts", "word": "apple", "book_id": "PG345"}))
    plan = turn.resolve("Теперь café")
    assert plan.entities.word == "café" and plan.entities.book_id == "PG345"
