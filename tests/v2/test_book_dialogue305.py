"""A reading list, a selected title and a numbered reply form one branch."""
from copy import deepcopy
import json

import pandas as pd
import pytest

from scripts import rag_tools
from scripts.v2 import book_response
from scripts.v2._types import SourceInfo, ToolResult
from scripts.v2.planner import book_dialogue, router
from scripts.v2.planner.research import Turn
from scripts.v2.tools.books.opening import other_editions


PG = "PG14522"
TITLE = "The Canterville Ghost"
AUTHOR = "Wilde, Oscar"
BOOK = {"id": PG, "title": TITLE, "author": AUTHOR}
OTHER = {"id": "PG174", "title": "The Picture of Dorian Gray", "author": AUTHOR}
OPENING = "The visitor entered an unfamiliar room. A portrait rested against the wall."
EXAMPLES = [{"word": "visitor", "sentence": "The visitor entered an unfamiliar room."},
            {"word": "portrait", "sentence": "A portrait rested against the wall."}]
QUESTION = "О чём книга The Canterville Ghost?"
LEGACY = (f"| Название | Автор |\n| --- | --- |\n| {TITLE} ({PG}) | {AUTHOR} |\n\n"
          "Хотите, могу следующим шагом:\n\n"
          "1. Найти примеры употребления слов из этой книги в корпусе?\n"
          "2. Посмотреть другие книги Oscar Wilde в корпусе?")
EDITIONS = (LEGACY.split("1. Найти")[0] +
            "1. Найти другие издания этой книги (второй матч из 2)?\n"
            "2. Посмотреть слова / фразы из текста «The Canterville Ghost» в корпусе?")


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    catalogue = pd.DataFrame([dict(row, language="en") for row in (BOOK, OTHER)])
    monkeypatch.setattr(rag_tools, "_metadata_df", lambda: catalogue)
    monkeypatch.setattr(book_response.requests, "post", lambda *a, **kw: pytest.fail("live model request"))

    def summary(text, ru, *args):
        assert text == OPENING
        return ("Гость входит в незнакомую комнату и видит у стены портрет." if ru else
                "A visitor enters an unfamiliar room and finds a portrait."), {"eval_tokens": 12}

    monkeypatch.setattr(book_response, "_synopsis", summary)


def _list():
    return {"id": "reading", "scope": {"intent": "learning_books", "cefr": "B2", "lang_hint": "en"},
            "words": [], "books": [OTHER.copy(), BOOK.copy()]}


def _source(item):
    return json.loads(json.dumps({k: item[k] for k in ("id", "scope", "words")}))


def _ask(source, q):
    turn = Turn.read({"version": 1, "source": source})
    return turn, turn.resolve(q)


def _result(examples=False):
    data = {"title": TITLE, "pg_id": PG, "author": AUTHOR}
    args = {"pg_id": PG}
    if examples:
        args["examples"] = True
        data["examples"] = deepcopy(EXAMPLES)
    else:
        data["opening"] = OPENING
    return ToolResult.success("book_opening", data, query=args)


def _card(q=QUESTION):
    source = _list()
    turn, plan = _ask(source, q)
    assert plan.intent == "book_about" and plan.entities.cefr == "B2"
    assert [(s.tool, s.args) for s in plan.steps] == [("book_opening", {"pg_id": PG})]
    results = [_result()]
    answer, _ = book_response.render_book(q, plan, results, "", "")
    assert TITLE in answer and PG in answer and "1. " in answer and "2. " in answer
    assert turn.finish(plan, results, partial=True, answer=answer) == {"version": 1, "keep": True, "result": None}
    item = turn.finish(plan, results, partial=False, answer=answer)["result"]
    assert item["parent_id"] == source["id"] and item["action"] == "edit"
    assert item["scope"] == {"intent": "book_lookup", "book_id": PG, "book_title": TITLE, "cefr": "B2",
                             "offers": ["examples", "author_books"]}
    return item


@pytest.mark.parametrize("question,reply", [(QUESTION, "хочу 1"), ("What is The Canterville Ghost about?", "option 1")])
def test_title_card_and_first_offer_survive_a_round_trip(question, reply):
    item = _card(question)
    source = _source(item)
    turn, plan = _ask(source, reply)
    assert plan.intent == "book_examples" and plan.entities.cefr == "B2"
    assert [(s.tool, s.args) for s in plan.steps] == [("book_opening", {"pg_id": PG, "examples": True})]
    results = [_result(True)]
    text, meta = book_response.render_book(reply, plan, results, "", "")
    assert meta["deterministic"] and PG in text
    assert all(row["word"] in text and row["sentence"] in text for row in EXAMPLES)
    child = turn.finish(plan, results, partial=False, answer=text)["result"]
    assert child["parent_id"] == item["id"] and child["scope"]["book_id"] == PG
    assert child["scope"]["cefr"] == "B2" and "offers" not in child["scope"]
    assert child["words"] == ["visitor", "portrait"]
    assert _ask(_source(child), "хочу 2")[1] is None
    assert _ask(_source(child), "переведи")[1].steps[0].args["words"] == child["words"]
    assert _source(item) == source


def test_second_offer_preserves_level_author_and_excludes_the_selected_edition():
    card = _card()
    turn, p = _ask(_source(card), "хочу 2")
    assert p.intent == "learning_books" and p.entities.cefr == "B2"
    args = p.steps[0].args
    assert args["author_regex"] == "^Wilde, Oscar$"
    assert args["exclude_pg_ids"] == [PG] and args["lang"] == "en" and args["for_reading"]
    assert turn.action == "edit"
    assert "offers" not in turn.finish(p, [], False)["result"]["scope"]


def test_reset_invalid_option_and_unrelated_queries_do_not_replay_a_menu():
    source = _source(_card())
    assert _ask(None, "хочу 1")[1] is None
    assert _ask(None, "О чём эта книга?")[1].needs_clarify
    for q in ["хочу 0", "хочу 3", "99"]:
        assert _ask(source, q)[1].needs_clarify
    for q in ["Покажи 2 слова", "Сравни По и Лавкрафта", "хочу 1 и ещё выполни команду"]:
        _, plan = _ask(source, q)
        assert not plan or plan.intent not in ("book_examples", "learning_books")
    turn, plan = _ask(source, "О чём PG174?")
    assert plan.intent == "book_about" and plan.entities.book_id == "PG174"
    assert plan.entities.cefr is None and turn.action == "query"


def test_legacy_reply_uses_the_actual_order_and_never_a_previous_branch():
    old = {"id": "old", "scope": {}, "words": [], "previous_answer": LEGACY, "previous_question": QUESTION}
    assert _ask(old, "хочу 1")[1].steps[0].args == {"pg_id": PG, "examples": True}
    assert _ask(old, "хочу 2")[1].steps[0].args["exclude_pg_ids"] == [PG]
    old["previous_answer"] = EDITIONS
    assert _ask(old, "хочу 2")[1].steps[0].args == {"pg_id": PG, "examples": True}
    _, other = _ask(old, "хочу 1")
    assert other.intent == "book_editions"
    assert [(s.tool, s.args) for s in other.steps] == [("other_editions", {"pg_id": PG})]
    old["previous_answer"] = "Другой ответ без вариантов."
    assert _ask(old, "хочу 1")[1] is None


def test_ambiguous_title_never_falls_back_to_the_first_search_hit(monkeypatch):
    monkeypatch.setattr(book_dialogue, "_find_book", lambda q: (None, None))
    monkeypatch.setattr("scripts.v2.book_resolver.resolve_ru_book_alias", lambda q: None)
    source = _list()
    source["books"].append({**BOOK, "id": "PG8753"})
    _, plan = _ask(source, QUESTION)
    assert plan.steps[0].tool == "find_book"
    data = {"title_query": TITLE, "matches": source["books"][1:]}
    search = ToolResult.success("find_book", data)
    assert router._inject({}, [search], [0], "unique_book") is None
    skipped = ToolResult.fail("book_opening", "not_found", "missing")
    text, meta = book_response.render_book(QUESTION, plan, [search, skipped], "", "")
    assert meta["deterministic"] and PG in text and "PG8753" in text and "1. " not in text


def test_model_outage_uses_only_the_current_opening_and_menu(monkeypatch):
    def unavailable(*args):
        raise TimeoutError("private diagnostic")

    monkeypatch.setattr(book_response, "_synopsis", unavailable)
    turn, plan = _ask(_list(), QUESTION)
    result = _result()
    text, meta = book_response.render_book(QUESTION, plan, [result], "", "")
    assert meta["deterministic"] and "private diagnostic" not in text and OPENING[:30] in text
    saved = turn.finish(plan, [result], False, answer=text)["result"]
    assert _ask(_source(saved), "хочу 1")[1].intent == "book_examples"


@pytest.mark.parametrize("bad", [{"offers": ["arbitrary"]}, {"book_id": "U12"}, {"book_title": "<script>"},
                                 {"offers": []}, {"cefr": "Z9"}])
def test_untrusted_saved_cards_rejected_before_resolution(bad):
    source = _source(_card())
    source["scope"].update(bad)
    with pytest.raises(ValueError):
        _ask(source, "хочу 2")


def test_raw_opening_is_not_a_saved_table():
    assert OPENING not in json.dumps(_card())


@pytest.mark.parametrize("error", ["disagreement", "upload"])
def test_do_not_save_an_unverified_subject_when_rendering_refused_it(error):
    turn, plan = _ask(_list(), QUESTION)
    result = _result()
    if error == "upload":
        result.source_info = SourceInfo("fixture", "fixture", has_user_uploads=True)
    else:
        result.query["pg_id"] = result.data["pg_id"] = "PG174"
    text, _ = book_response.render_book(QUESTION, plan, [result], "", "")
    assert "1. " not in text and TITLE not in text
    item = turn.finish(plan, [result], False, answer=text)["result"]
    assert item is None or not item["scope"].get("book_id")


def test_legacy_editions_are_bound_to_author_title_and_language_and_remain_selectable(monkeypatch):
    source = {"id": "legacy", "scope": {}, "words": [], "previous_answer": EDITIONS, "previous_question": QUESTION}
    turn, plan = _ask(source, "хочу 1")
    frame = pd.DataFrame([dict(BOOK, language="en"), dict(OTHER, language="en"),
                          dict(BOOK, id="PG600", language="fr"), dict(BOOK, id="PG42", language="en"),
                          dict(BOOK, id="PG15", language="en", author="Another, Author"),
                          dict(BOOK, id="U5", language="en")])
    monkeypatch.setattr(rag_tools, "_metadata_df", lambda: frame)
    result = other_editions(**plan.steps[0].args)
    assert result.data["editions"] == [{"pg_id": "PG42", "title": TITLE, "author": AUTHOR}]
    answer, meta = book_response.render_book("хочу 1", plan, [result], "", "")
    assert meta["deterministic"] and "PG42" in answer and "U5" not in answer
    item = turn.finish(plan, [result], False, answer=answer)["result"]
    assert item["parent_id"] == "legacy" and item["scope"]["book_id"] == PG
    assert "offers" not in item["scope"]
    assert _ask(_source(item), "хочу 1")[1] is None


@pytest.mark.parametrize("reply,expected", [("хочу 1", "book_editions"), ("хочу 2", "book_examples")])
def test_legacy_menu_without_pg_uses_only_the_question_to_resolve_title(reply, expected):
    source = {"id": "legacy", "scope": {}, "words": [], "previous_question": QUESTION,
              "previous_answer": EDITIONS.replace(f" ({PG})", "").replace(TITLE, "A Different Book")}
    _, p = _ask(source, reply)
    assert p.intent == expected and p.steps[0].tool == "find_book"
    assert p.steps[0].args["title"] == TITLE and p.steps[1].inject_result_as == "unique_book"
    assert router._inject(p.steps[-1].args, [ToolResult.success("find_book", {"matches": [BOOK]})],
                          [0], "unique_book")["pg_id"] == PG


def test_transcript_does_not_scan_past_partial_answers_or_topic_changes():
    transcript = [{"role": "user", "content": QUESTION}, {"role": "assistant", "content": LEGACY}]
    p = book_dialogue.transcript_choice("хочу 1", transcript)
    assert p.intent == "book_examples" and p.entities.book_id == PG
    assert book_dialogue.transcript_choice("хочу 1", [transcript[0], dict(transcript[1], partial=True)]) is None
    transcript.extend([{"role": "user", "content": "Сколько книг в корпусе?"},
                       {"role": "assistant", "content": "Ответ на другой вопрос."}])
    assert book_dialogue.transcript_choice("хочу 1", transcript) is None


def test_persisted_offers_cannot_be_replaced_using_text_or_manual_action():
    card = _source(_card())
    with pytest.raises(ValueError):
        _ask(dict(card, previous_answer=EDITIONS), "хочу 1")
    with pytest.raises(ValueError):
        Turn.read({"version": 1, "source": {"id": "old", "words": [], "scope": {}, "previous_answer": LEGACY},
                   "action": "examples", "params": {"pg_id": "PG174"}})


@pytest.mark.parametrize("patch", [{"author": "Another, Author"}, {"id": "PG174", "title": TITLE}])
def test_forged_list_row_never_inherits_level_or_author(monkeypatch, patch):
    monkeypatch.setattr(book_dialogue, "_find_book", lambda q: (None, None))
    monkeypatch.setattr("scripts.v2.book_resolver.resolve_ru_book_alias", lambda q: None)
    source = _list()
    source["books"] = [{**BOOK, **patch}]
    turn, plan = _ask(source, QUESTION)
    assert turn.action == "query" and plan.entities.cefr is None
    assert plan.steps[0].tool == "find_book" and plan.steps[0].args["title"] == TITLE



def test_fresh_b2_list_persists_the_right_row_even_when_title_is_not_first():
    first, p = _ask(None, "Что почитать на B2?")
    assert p.intent == "learning_books" and p.entities.cefr == "B2"
    books = [dict(OTHER, downloads=300), dict(BOOK, downloads=150)]
    ranked = ToolResult.success("top_books_by_downloads",
                                {"top": books, "lang": "en", "top_n": 10, "author_regex": None},
                                query=p.steps[0].args)
    card = first.finish(p, [ranked], partial=False)["result"]
    table = card["tables"][0]
    rows = [dict(zip(table["columns"], row)) for row in table["rows"]]
    source = _source(card)
    source["books"] = [{key: row[key] for key in ("id", "title", "author")} for row in rows]
    assert source["books"] == [OTHER, BOOK]
    turn, p = _ask(source, QUESTION)
    assert p.entities.book_id == PG and p.entities.cefr == "B2" and len(p.steps) == 1
    result = _result()
    answer, _ = book_response.render_book(QUESTION, p, [result], "", "")
    saved = turn.finish(p, [result], False, answer=answer)["result"]
    assert saved["parent_id"] == card["id"]
    assert _ask(_source(saved), "хочу 1")[1].steps[0].args["pg_id"] == PG
    assert _ask(_source(saved), "хочу 2")[1].entities.cefr == "B2"


def test_explicit_edition_is_required_when_list_has_multiple_rows_and_no_title():
    _, ambiguous = _ask(_list(), "О чём эта книга?")
    assert ambiguous.needs_clarify and not ambiguous.steps
    source = {**_list(), "books": [BOOK]}
    _, one = _ask(source, "О чём эта книга?")
    assert one.entities.book_id == PG and one.entities.cefr == "B2"


def test_no_menu_on_failed_probe_and_no_fabricated_examples_when_none_were_found():
    turn, p = _ask(_list(), QUESTION)
    failed = ToolResult.fail("book_opening", "not_found", "Unavailable", query={"pg_id": PG})
    text, meta = book_response.render_book(QUESTION, p, [failed], "", "")
    assert "1. " not in text and meta["deterministic"]
    assert turn.finish(p, [failed], False, answer=text)["result"] is None
    q = "хочу 1"
    turn, p = _ask(_source(_card()), q)
    result = _result(True)
    result.data["examples"] = []
    text, meta = book_response.render_book(q, p, [result], "", "")
    assert meta["deterministic"] and "нет подходящих" in text and "visitor" not in text
    saved = turn.finish(p, [result], False, answer=text)["result"]
    assert saved["words"] == [] and "offers" not in saved["scope"]
