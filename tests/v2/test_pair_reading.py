"""Selected author comparisons should stay scoped, including short exchanges."""
from copy import deepcopy
import re

import pytest

from scripts.v2._types import ToolResult
from scripts.v2.planner import research, router
from scripts.v2.planner.entities import Entities
from scripts.v2.planner.pair_reading import direct_pair_plan, pair_plan


POE = "Poe, Edgar Allan"
LOVECRAFT = "Lovecraft, H. P. (Howard Phillips)"
PAIR = {"intent": "author_compare", "authors": [POE, LOVECRAFT]}
REQUEST = "а кого легче читать? и покажи пару книг с уровнем чтения"


def test_two_independent_pools_with_exact_literal_names():
    source = deepcopy(PAIR)
    p = pair_plan(REQUEST, source)
    assert source == PAIR
    assert p.intent == "book_readability_compare"
    assert p.entities.raw_misc["author_pair"] == PAIR["authors"]
    assert p.entities.raw_misc["author_pair"] is not source["authors"]
    assert p.entities.top_n == 1 and p.entities.cefr is None
    assert len(p.steps) == 8 and p.expected_cost == "heavy"
    for pool, author in enumerate(PAIR["authors"]):
        s = p.steps[pool]
        assert s.tool == "top_books_by_downloads" and not s.depends_on and not s.fan_out
        assert s.args == {"top": 3, "for_reading": True, "lang": "en",
                          "author_regex": research._literal_selector(author) + "$"}
        assert re.fullmatch(s.args["author_regex"], author)
        assert not re.fullmatch(s.args["author_regex"], author + " Jr.")
        assert not re.fullmatch(s.args["author_regex"], author.replace(".", "x") + " ")
        for rank in range(3):
            step = p.steps[2 + pool * 3 + rank]
            assert step.tool == "book_readability" and step.args == {} and step.optional
            assert step.depends_on == [pool] and step.inject_result_as == f"pg_id@{rank}"


def test_short_first_pool_does_not_shift_second_pool(monkeypatch):
    p = pair_plan(REQUEST, PAIR)
    scored = []

    def dispatch(name, args, **kw):
        if name == "top_books_by_downloads":
            ids = ["PG1"] if args["author_regex"].startswith("^Poe,") else ["PG4", "PG5", "PG6"]
            return ToolResult.success(name, {"top": [{"id": pg} for pg in ids]}, query=args)
        assert name == "book_readability"
        scored.append(args["pg_id"])
        return ToolResult.success(name, {}, query=args)

    monkeypatch.setattr(router, "dispatch", dispatch)
    result = router.execute(p)
    assert scored == ["PG1", "PG4", "PG5", "PG6"]
    assert [ev.step_idx for ev in result.events if ev.kind == "step_skip"] == [3, 4]
    assert len(result.results) == 8
    assert [r.query["pg_id"] for r in result.results[5:]] == ["PG4", "PG5", "PG6"]


@pytest.mark.parametrize("question, count, level", [
    ("Кого легче читать?", None, None),
    ("Ну а у кого из них язык попроще?", None, None),
    ("Кого бы ты посоветовал для B2?", None, "B2"),
    ("С кого лучше начать?", None, None),
    ("Whose prose is easier to read?", None, None),
    ("Кто из них проще читается?", None, None),
    ("Чьи книги сложнее?", None, None),
    ("С кого лучше начать читать?", None, None),
    ("А если у меня В2?", None, "B2"),
    ("Кто из них пишет проще?", None, None),
    ("Покажи пару книг с уровнями чтения", 1, None),
    ("Дай две книги с уровнем B1", 1, "B1"),
    ("Покажи по одной книге", 1, None),
    ("По две книги на каждого", 2, None),
    ("Давай по паре книг", 2, None),
    ("А теперь по 2", 2, None),
    ("По 3 для С1", 3, "C1"),
    ("По или Лавкрафт, кого читать легче?", None, None),
    ("Кого проще читать, Лавкрафта или По?", None, None),
    ("Who's easier to read?", None, None),
    ("Which of them is easier for B2?", None, "B2"),
    ("Show a couple of books with reading levels", 1, None),
    ("What about B1?", None, "B1"),
    ("Give me two books per author at B2", 2, "B2"),
    ("Now 3 each", 3, None),
    ("Compare their readability", None, None),
])
def test_implicit_and_explicit_pairs(question, count, level):
    p = pair_plan(question, PAIR)
    assert p.intent == "book_readability_compare" and p.entities.raw_misc["author_pair"] == PAIR["authors"]
    assert (p.entities.top_n, p.entities.cefr) == (count, level)


def test_level_and_display_count_are_inherited_independently():
    scope = dict(PAIR, top_n=1)
    for question, count, level in [
            ("А для B2?", 1, "B2"), ("А теперь по 2", 2, "B2"),
            ("What about B1?", 2, "B1"), ("Покажи по книге", 1, "B1")]:
        p = pair_plan(question, scope)
        assert p.intent == "book_readability_compare" and len(p.steps) == 8
        assert (p.entities.top_n, p.entities.cefr) == (count, level)
        scope.update(top_n=p.entities.top_n, cefr=p.entities.cefr)


@pytest.mark.parametrize("q", [
    "А кого легче читать?", "Кого из них проще читать?", "А кто проще?",
    "А что у них почитать?", "Who is easier to read?", "Which of them is easier to read?",
    "Which one is easier?", "Which of the two is easier?", "What should I read by them?",
    "Who should I read first?", "Which one should I read first?",
    "Is it easier to read Poe or Lovecraft?",
])
def test_implicit_question_does_not_need_a_second_sentence_or_named_authors(q):
    p = pair_plan(q, dict(PAIR, top_n=20, pos_filter=["NOUN"]))
    assert p.entities.raw_misc["author_pair"] == [POE, LOVECRAFT]
    assert p.entities.cefr is None and p.entities.top_n is None
    assert not p.entities.pos_filter


@pytest.mark.parametrize("q", [
    "А если я B2?", "А для моего B2?", "А для моего уровня В2?",
    "What if I'm B2?", "What if I have a B2 level?", "What about my B2?",
])
def test_brief_level_edit_after_a_comparison(q):
    p = pair_plan(q, dict(PAIR, reading=True, top_n=1))
    assert p.entities.raw_misc["author_pair"] == PAIR["authors"]
    assert (p.entities.top_n, p.entities.cefr) == (1, "B2")


@pytest.mark.parametrize("q", ["А теперь по две", "And now two each"])
def test_brief_quantity_edit_does_not_treat_a_preposition_as_poe(q):
    p = pair_plan(q, dict(PAIR, reading=True, top_n=1, cefr="B2"))
    assert p.entities.raw_misc["author_pair"] == PAIR["authors"]
    assert (p.entities.top_n, p.entities.cefr) == (2, "B2")


@pytest.mark.parametrize("question, side, count, level", [
    ("А у первого?", 0, 1, "B2"),
    ("А у второго?", 1, 1, "B2"),
    ("А у По?", 0, 1, "B2"),
    ("У По две книги для В1", 0, 2, "B1"),
    ("А у Лавкрафта?", 1, 1, "B2"),
    ("Что почитать у Лавкрафта для B1?", 1, 1, "B1"),
    ("What about the first author?", 0, 1, "B2"),
    ("What about the second one?", 1, 1, "B2"),
    ("Show two books by Poe", 0, 2, "B2"),
    ("And Lovecraft?", 1, 1, "B2"),
])
def test_selecting_one_author_keeps_the_level_but_drops_the_pair(question, side, count, level):
    p = pair_plan(question, dict(PAIR, top_n=1, cefr="B2"))
    assert p.intent == "learning_books" and "author_pair" not in p.entities.raw_misc
    assert p.steps[0].args["author_regex"] == research._literal_selector(PAIR["authors"][side]) + "$"
    assert (p.entities.top_n, p.entities.cefr) == (count, level)


def test_subjects_follow_the_selected_comparison_not_a_fixed_author_order():
    scope = dict(PAIR, authors=["Wilde, Oscar", "Doyle, Arthur Conan"], reading=True, top_n=2)
    for q in ("А у второго?", "А что почитать у Дойла?", "What about Arthur Conan Doyle?"):
        p = pair_plan(q, scope)
        assert p.entities.author_regex == "^Doyle, Arthur Conan$" and p.entities.top_n == 2
    assert pair_plan("А у Уайльда?", scope).entities.author_regex == "^Wilde, Oscar$"
    assert pair_plan("Кого проще читать, По или Лавкрафта?", scope) is None


@pytest.mark.parametrize("question", [
    "Сравни По и Лавкрафта по стилю", "А теперь по стилю", "Покажи 2 слова у второго",
    "Переведи слово read", "А кого легче читать, Дойла или Уайльда?",
    "А у Дойла?", "Что почитать у Неизвестного?", "Сложнее ли читать Дойла, чем По?",
    "А у третьего?", "Кого легче читать, По или Кристи?", "А для B2 вообще?",
    "Уровень чтения Dracula", "Подбери книги на французском", "Книги про море для B2",
    "Какие книги кроме По подходят для B2?", "Which is easier to read, Dracula or Hamlet?",
    "Show 2 books by Dickens", "Reading level of PG1661", "Any books about London?",
    "Compare Poe and Lovecraft", "Who has more downloads?", "Who else is easier to read?",
    "Покажи ещё", "Только 2", "А у кого богаче лексика?", "Сравни стиль этих авторов",
])
def test_new_subject_or_unsupported_constraint_is_not_claimed(question):
    assert pair_plan(question, PAIR) is None


@pytest.mark.parametrize("patch", [
    {"intent": "author_closest"}, {"authors": [POE]}, {"authors": [POE, POE]},
    {"authors": [POE, "^.*$"]}, {"authors": [POE, {"name": LOVECRAFT}]},
    {"authors": [POE, LOVECRAFT, "Austen, Jane"]}, {"top_n": True}, {"cefr": "X9"},
])
def test_invalid_snapshot_cannot_become_a_tool_selector(patch):
    assert pair_plan(REQUEST, {**PAIR, **patch}) is None


@pytest.mark.parametrize("q", ["Теперь по 4", "По 0 книг", "B1 или B2?", "Три книги", "По 1 и по 2"])
def test_no_silent_truncation_or_ambiguous_level(q):
    p = pair_plan(q, PAIR)
    assert p.needs_clarify and p.authoritative_clarify and not p.steps


@pytest.mark.parametrize("q", [
    "Кого проще читать, По или Лавкрафта?",
    "Кого проще читать, Эдгара Аллана По или Говарда Лавкрафта?",
    "Which is easier to read, Edgar Allan Poe or H. P. Lovecraft?",
    "Compare the readability of Poe and Lovecraft",
])
def test_direct_request_needs_two_resolved_names_and_a_reading_signal(monkeypatch, q):
    from scripts.v2.entity_resolver_v6 import prominence
    e = Entities(author_regex="^Poe,", multi_author_regex=["^Lovecraft,"])
    catalog = {POE: {}, LOVECRAFT: {}, "Poe, Another": {}}
    monkeypatch.setattr(prominence, "get_prominence_index", lambda: {"by_canonical": catalog})
    assert direct_pair_plan(q, e) is None
    del catalog["Poe, Another"]
    assert direct_pair_plan(q, e).entities.raw_misc["author_pair"] == PAIR["authors"]
    assert direct_pair_plan("Сравни По и Лавкрафта по стилю", e) is None
    assert direct_pair_plan("Кто легче читается?", e) is None
    assert direct_pair_plan("Покажи две книги По", e) is None
    assert direct_pair_plan("Doyle or Lovecraft, who is easier?", e) is None
    e.multi_author_regex.append("^Doyle,")
    assert direct_pair_plan(q, e) is None
