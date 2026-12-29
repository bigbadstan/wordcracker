"""Regression tests for changing task inside a selected research branch."""
from copy import deepcopy
import json

import pytest

from scripts.v2._types import ToolResult
from scripts.v2.planner import followups, research
from scripts.v2.planner.entities import Entities
from scripts.v2.planner.plan import build
from scripts.v2.planner.research import Turn, recover_style_scope

STYLE = "на кого по стилю похож Doyle"
Q = "мне подойдёт, если у меня B2? какие книги?"
NAME = "Doyle, Arthur Conan"
PIVOT = {"intent": "author_closest", "author_label": "doyle", "author_name": NAME}


def next_turn(result):
    source = {k: result[k] for k in ("id", "scope", "words")}
    return Turn.read(json.loads(json.dumps({"version": 1, "source": source})))


def focused(scope=PIVOT):
    return next_turn({"id": "style", "scope": scope, "words": []})


def test_actual_style_to_reading_is_an_edit_using_the_pivot_and_not_the_top_neighbor():
    seed = build("author_closest", Entities(
        author_regex="^Doyle,", author_label="doyle", top_n=3,
        author_clarify_candidates=[{"name": NAME}, {"name": "Doyle, Richard"}]))
    rows = [{"author": "Thorne, Guy", "delta": .4237, "books_in_training": 16}]
    data = {"pivot_author": NAME, "top": rows, "metric_explanations": [{"metric": "burrows_delta"}]}
    result = ToolResult.success("author_influences", data)
    active = Turn().finish(seed, [result], False)["result"]
    assert active["scope"] == dict(PIVOT, neighbors=["Thorne, Guy"])
    assert len(active["tables"]) == 1 and "Thorne" in str(active["tables"])
    assert "metric_explanations" not in str(active["tables"])
    original = deepcopy(active)
    for q, level in [(Q, "B2"), ("А теперь B1?", "B1"), ("Now C1", "C1")]:
        t = next_turn(active)
        p = t.resolve(q)
        assert p.intent == "learning_books" and p.entities.cefr == level
        assert p.steps[0].args == {"lang": "en", "author_regex": "^" + NAME, "top": 10, "for_reading": True}
        assert all(step.tool == "book_readability" and step.inject_result_as == f"pg_id@{i}"
                   for i, step in enumerate(p.steps[1:]))
        assert len(p.steps) == 11
        saved = t.finish(p, [], False)["result"]
        assert saved["parent_id"] == active["id"] and saved["action"] == "edit"
        active = saved
    assert next_turn(original).resolve("его фирменные слова").steps[0].args["author_regex"] == "^" + NAME


@pytest.mark.parametrize("q", ["Какие у него книги?", "а на B1?", "Which books would suit me at B2?",
                               "Какие книги этого автора подойдут мне на B2?",
                               "Which books by this author are suitable for B2?", "Книги Дойла для B2",
                               "Что почитать?", "какие из его книг подойдут для B2?"])
def test_implicit_focus(q):
    assert focused().resolve(q).steps[0].args["author_regex"] == "^" + NAME


@pytest.mark.parametrize("q", ["Что почитать вообще для B2?", "Какие книги на английском подойдут для B2?",
                               "Books at B2 in general", "Книги американских авторов для B2"])
def test_new_subject_resets_the_branch(q):
    t = focused()
    p = t.resolve(q)
    assert p.intent == "learning_books" and not p.entities.author_regex
    assert t.action == "query"


@pytest.mark.parametrize("q", ["Какие их книги подойдут для B2?", "Какие книги этих авторов подойдут для B2?",
                               "Which of those authors have B2 books?", "Books by Unknownname for B2",
                               "Книги Несуществующего для B2", "Книги не Дойла для B2"])
def test_ambiguous_plural_exclusion_or_unknown_author_never_maps_to_the_pivot(q):
    p = focused().resolve(q)
    assert p.needs_clarify and not p.steps


def test_language_country_and_cefr_are_separate():
    s = {"intent": "book_recommendation", "country": "FR", "lang_hint": "en"}
    t = focused(s)
    p = t.resolve("А теперь только на французском")
    assert p.steps[0].args == {"lang": "fr", "country": "FR", "top": 20}
    u = next_turn(t.finish(p, [], False)["result"])
    p = u.resolve("Now only in English")
    assert p.steps[0].args == {"lang": "en", "country": "FR", "top": 20}
    v = next_turn(u.finish(p, [], False)["result"])
    p = v.resolve("Теперь B2")
    assert p.intent == "learning_books"
    assert p.steps[0].args == {"lang": "en", "country": "FR", "top": 10, "for_reading": True}
    assert len(p.steps) == 11


def test_other_author_and_earlier_source_are_independent():
    t = focused()
    state = t.finish(t.resolve(Q), [], False)["result"]
    other = next_turn(state).resolve("А у Уайльда?")
    assert other.entities.cefr == "B2" and "Wilde" in other.entities.author_regex
    assert next_turn(state).resolve("Теперь B1").entities.author_regex == "^" + NAME
    assert focused().resolve("А у Эдгара По?").intent == "author_closest"


def test_word_branch_keeps_the_author_but_not_a_previous_pos_or_count_on_task_change():
    s = dict(PIVOT, intent="author_vocab", pos_filter=["ADJ"], top_n=2)
    src = {"id": "w", "scope": s, "words": ["dear", "great"]}
    t = Turn.read({"version": 1, "source": src, "action": "usage"})
    r = ToolResult.success("word_usage_reference", {"rows": [{"word": "dear"}, {"word": "great"}]})
    saved = t.finish(t.resolve("сейчас"), [r], False)["result"]
    assert saved["scope"] == s
    p = next_turn(saved).resolve(Q)
    assert p.entities.author_regex == "^" + NAME and not p.entities.pos_filter and not p.entities.top_n


def test_only_the_source_record_question_can_restore_an_old_pivot(monkeypatch):
    from scripts import rag_tools
    monkeypatch.setattr(rag_tools, "_burrows_load", lambda: {
        "authors": ["Thorne, Guy", "Doyle, Richard", NAME], "book_counts": [250, 8, 122]})
    assert recover_style_scope(STYLE) == PIVOT
    assert recover_style_scope("Какие книги Дойла?") == {}
    assert recover_style_scope(STYLE * 100) == {}
    history = [{"role": "user", "content": STYLE}, {"role": "assistant", "content": "Thorne, Guy"}]
    assert followups.resolve(Q, history).entities.author_regex == "^" + NAME
    assert followups.resolve(Q, history + [{"role": "user", "content": "Кто ты?"},
                                          {"role": "assistant", "content": NAME}]).entities.author_regex is None
    monkeypatch.setattr(rag_tools, "_burrows_load", lambda: None)
    assert recover_style_scope(STYLE) == {}


@pytest.mark.parametrize("value", ["Poe, Edgar", "Doyle, .*", "Doyle, a|b", "Doyle, Arthur$",
                                    "Doyle, [abc]", "Doyle, (?:.*)"])
def test_cannot_inject_selectors_from_a_snapshot(value):
    with pytest.raises(ValueError):
        focused(dict(PIVOT, author_name=value))


def test_canonical_parentheses_and_initials_are_literal():
    scope = dict(PIVOT, author_label="lovecraft", author_name="Lovecraft, H. P. (Howard Phillips)")
    p = focused(scope).resolve(Q)
    assert p.steps[0].args["author_regex"] == r"^Lovecraft, H\. P\. \(Howard Phillips\)"
    assert research._scope(p)["author_name"] == scope["author_name"]


def test_a_wrong_pivot_is_not_exported():
    e = Entities(author_regex="^Doyle,", author_label="doyle")
    p = build("author_closest", e)
    assert not research._scope(p, [ToolResult.success("author_influences", {"pivot_author": "Thorne, Guy"})])
    assert not research._scope(p, [ToolResult.success("wrong_tool", {"pivot_author": NAME})])


@pytest.mark.parametrize("prompt,name", [
    ("Какие книги первого автора из таблицы подойдут на B2?", "Thorne, Guy"),
    ("А что почитать у второго на В2?", "Brady, Cyrus Townsend"),
    ("Books by the first author for B2?", "Thorne, Guy"),
    ("Книги автора № 2 на B2", "Brady, Cyrus Townsend"),
])
def test_ranking_is_local_to_the_selected_branch(prompt, name):
    scope = dict(PIVOT, neighbors=["Thorne, Guy", "Brady, Cyrus Townsend"])
    t = focused(scope)
    p = t.resolve(prompt)
    assert p.intent == "learning_books" and p.entities.cefr == "B2"
    assert p.steps[0].args["author_regex"] == f"^{name}$" and t.action == "edit"
    saved = t.finish(p, [], False)["result"]
    assert saved["scope"]["author_name"] == name and "neighbors" not in saved["scope"]
    assert next_turn(saved).resolve("А теперь В1?").steps[0].args["author_regex"] == f"^{name}$"
    assert focused(scope).resolve(Q.replace("B2", "В2")).entities.author_regex == "^" + NAME


@pytest.mark.parametrize("q", ["Книги 99-го автора на B2", "Книги первого и второго автора на B2",
                               "Books by the second author for B2", "Книги автора №0 на B2"])
def test_unknown_rank_does_not_fall_back_to_pivot(q):
    p = focused(dict(PIVOT, neighbors=["Thorne, Guy"])).resolve(q)
    assert p.needs_clarify and not p.steps


@pytest.mark.parametrize("names", [[".*"], ["Y"]*31, ["X", "X"], ["^X"], [None], [1234], "1"])
def test_rank_names_are_bounded_literal_labels(names):
    with pytest.raises(ValueError):
        focused(dict(PIVOT, neighbors=names))


def test_explicit_country_is_independent_of_implicit_book_language():
    p = focused().resolve("Books by French authors for B2")
    assert p.steps[0].args == {"top": 10, "country": "FR", "lang": "en", "for_reading": True}
    assert focused().resolve("French books by German authors for B2").steps[0].args["lang"] == "fr"
