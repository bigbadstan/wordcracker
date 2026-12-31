"""Dialogue regression tests across changes of task and selected branch."""
import pytest

from scripts.v2 import rag_v2
from scripts.v2._types import ToolResult
from scripts.v2.entity_resolver_v6 import prominence
from scripts.v2.planner import history, research
from scripts.v2.planner.entities import Entities
from scripts.v2.planner.plan import build

A = "сравни По и Лавкрафта по стилю"
B = "а кого легче читать? и покажи пару книг с уровнем чтения"
NAMES = ["Poe, Edgar Allan", "Lovecraft, H. P. (Howard Phillips)"]
SCOPE = {"intent": "author_compare", "authors": NAMES}


def _source(scope, **extra):
    return {"version": 1, "source": {"id": "chosen", "scope": scope, "words": [], **extra}}


def _style():
    selectors = ["^Poe, Edgar Allan", "^Lovecraft,"]
    p = build("author_compare", Entities(author_regex=selectors[0], multi_author_regex=selectors[1:]))
    probes = [ToolResult.success("author_metadata", {"authors_matched": [name]},
                                 query={"author_regex": regex}) for name, regex in zip(NAMES, selectors)]
    return p, probes


def test_comparison_is_a_subject_even_without_a_word_table():
    plan, probes = _style()
    item = research.Turn().finish(plan, probes, False)["result"]
    assert item["scope"] == SCOPE
    turn, transcript = rag_v2._dialogue_context(B, _transcript("Dickens"), _source(item["scope"]))
    assert not transcript
    p = rag_v2._plan_turn(B, transcript, turn, None).plan
    assert p.intent == "book_readability_compare" and p.entities.top_n == 1
    assert p.entities.raw_misc["author_pair"] == NAMES
    assert turn.finish(p, [], True) == {"version": 1, "result": None, "keep": True}
    result = turn.finish(p, [], False)["result"]
    assert result["parent_id"] == "chosen" and result["scope"] == dict(SCOPE, top_n=1, reading=True)
    assert "Нет проверенных данных" in rag_v2.render_evidence(p, [], question=B)


def test_mismatched_metadata_cannot_supply_authors():
    plan, probes = _style()
    assert not research._scope(plan, probes[::-1])
    assert not research._scope(plan, probes[:1])
    probes[0].data["authors_matched"].append("Poe, Clarence")
    assert not research._scope(plan, probes)
    probes[0].data["authors_matched"] = ["Doyle, Arthur Conan"]
    assert not research._scope(plan, probes)


@pytest.mark.parametrize("bad", [
    {"authors": [NAMES[0]]}, {"authors": [NAMES[0], NAMES[0]]},
    {"authors": ["^.*$", NAMES[1]]}, {"reading": False}, {"cefr": "B2"},
    {"reading": True, "top_n": 4}, {"reading": True, "pos_filter": ["NOUN"]},
    {"reading": True, "cefr": []}, {"top_n": True}, {"author_name": "Doyle"},
])
def test_invalid_subject_never_becomes_a_tool_filter(bad):
    with pytest.raises(ValueError):
        research.Turn.read(_source({**SCOPE, **bad}))


def test_edits_retain_the_subject_and_reset_incompatible_filters():
    scope = dict(SCOPE, pos_filter=["NOUN"], top_n=2)
    for q, intent, fields in [
        (B, "book_readability_compare", {"top_n": 1, "reading": True}),
        ("а для B2?", "book_readability_compare", {"top_n": 1, "reading": True, "cefr": "B2"}),
        ("покажи ещё", "book_readability_compare", {"top_n": 3, "reading": True, "cefr": "B2"}),
        ("а какие у них характерные слова?", "author_compare", {}),
        ("а прилагательные?", "author_compare", {"pos_filter": ["ADJ"]}),
        ("покажи ещё", "author_compare", {"pos_filter": ["ADJ"], "top_n": 40}),
    ]:
        t = research.Turn.read(_source(scope))
        p = t.resolve(q)
        assert p.intent == intent and t.action == "edit"
        scope = research._scope(p)
        assert scope == {**SCOPE, **fields}
    t = research.Turn.read(_source(scope))
    p = t.resolve("А у второго?")
    assert p.intent == "author_vocab" and p.entities.pos_filter == ["ADJ"]
    assert research._scope(p)["author_name"] == NAMES[1]


def test_named_switch_is_independent_and_the_order_is_not_hardcoded():
    names = ["Wilde, Oscar", "Doyle, Arthur Conan"]
    scope = dict(SCOPE, authors=names, reading=True, cefr="B2", top_n=1)
    t = research.Turn.read(_source(scope))
    p = t.resolve("А у первого?")
    assert research._scope(p)["author_name"] == names[0]
    t = research.Turn.read(_source(scope))
    p = t.resolve("Какие книги По подойдут на B2?")
    assert t.action == "query" and (p is None or "author_pair" not in p.entities.raw_misc)


def _transcript(*questions):
    return [row for q in questions for row in (
        {"role": "user", "content": q}, {"role": "assistant", "content": "Other names: Doyle, Wilde"})]


def test_legacy_clients_replay_only_uninterrupted_edits(monkeypatch):
    monkeypatch.setattr(prominence, "get_prominence_index", lambda: {"by_canonical": dict.fromkeys(NAMES)})
    assert history.local_followup_plan(B, _transcript(A)).entities.raw_misc["author_pair"] == NAMES
    p = history.local_followup_plan("теперь по две", _transcript(A, B, "для В2?"))
    assert p.entities.raw_misc["author_pair"] == NAMES and p.entities.top_n == 2 and p.entities.cefr == "B2"
    for transcript in (_transcript(A, "сколько книг в корпусе?"), _transcript(A)[:-1], _transcript("Что такое По?")):
        p = history.local_followup_plan(B, transcript)
        assert not p or "author_pair" not in p.entities.raw_misc
    t = research.Turn.read(_source({}, compare_question=A))
    assert t.resolve(B).entities.raw_misc["author_pair"] == NAMES
    with pytest.raises(ValueError):
        research.Turn.read(_source(SCOPE, compare_question=A))


def test_empty_selected_branch_cannot_recover_an_unrelated_pair():
    t, history_rows = rag_v2._dialogue_context(B, _transcript(A), _source({}))
    assert not history_rows
    p = t.resolve(B)
    assert not p or "author_pair" not in p.entities.raw_misc


def test_catalogue_resolution_is_symmetric_even_with_initials(monkeypatch):
    from types import SimpleNamespace
    from scripts.v2.entity_resolver_v6 import main
    from scripts.v2.entity_resolver_v6.types import Decision
    from scripts.v2.planner.entities import extract

    def resolve(q, key, selector):
        person = next(n for n in NAMES if n.startswith(selector[1:]))
        return SimpleNamespace(decision=Decision.RESOLVED, resolved=SimpleNamespace(key="^" + person))

    monkeypatch.setattr(main, "resolve_v6_for_alias", resolve)
    monkeypatch.setattr(prominence, "get_prominence_index", lambda: {
        "by_canonical": dict.fromkeys([*NAMES, "Poe, Clarence Hamilton"])})
    for q, names in ((A, NAMES), ("сравни Лавкрафта и По по стилю", NAMES[::-1])):
        e = extract(q)
        assert [e.author_regex, *e.multi_author_regex] == [research._literal_selector(n) for n in names]
        assert research.recover_comparison_scope(q)["authors"] == names
