"""Book and language constraints must survive routing, data joins and rendering."""
import sqlite3
from unittest.mock import patch

import pandas as pd
import pytest

from scripts.v2 import rag_v2
from scripts.v2._types import ToolResult
from scripts.v2.evidence_render import render_evidence
from scripts.v2.planner import entities, history, intent, plan, router
from scripts.v2.tools.books.top_books import top_books_by_country
from scripts.v2.tools.search import hybrid

READ = "Какие книги на английском подойдут для B1?"
COUNTRY = "Нет, именно книги британских авторов"
VOCAB = "Какие прилагательные характерны для The Picture of Dorian Gray?"


def _plan(q):
    return plan.build(intent.classify(q).label, entities.extract(q))


def _history(*turns):
    return [msg for turn in turns for msg in (
        {"role": "user", "content": turn}, {"role": "assistant", "content": "C2"},
    )]


@pytest.mark.parametrize("q", [READ, "Книги на английском для B1 без архаизмов"])
def test_level_with_intervening_language(q):
    p = _plan(q)
    assert p.intent == "learning_books"
    assert p.steps[0].args == {"lang": "en", "top": 10, "for_reading": True}
    assert p.entities.cefr == "B1" and len(p.steps) == 11
    assert p.entities.exclude_archaic == ("без архаизмов" in q)


@pytest.mark.parametrize("q,country,lang", [
    ("Французские книги американских авторов", "US", "fr"),
    ("Английские книги французских авторов", "FR", "en"),
    ("English books by French authors", "FR", "en"),
    ("French books by English authors", "GB", "fr"),
])
def test_language_of_book_is_not_author_origin(q, country, lang):
    p = _plan(q)
    assert p.intent == "book_recommendation"
    assert p.steps[0].tool == "top_books_by_country"
    assert p.steps[0].args == {"country": country, "lang": lang, "top": 20}


@pytest.mark.parametrize("q", [
    "Какие книги одновременно только на французском и только на английском?",
    "Recommend books only in English and only in French.",
])
def test_incompatible_exclusive_languages_require_clarification(q):
    p = _plan(q)
    assert p.needs_clarify and p.authoritative_clarify and not p.steps
    assert ("language" if q.startswith("Recommend") else "язык") in p.clarify_question
    with patch.object(rag_v2.obs_mod, "log_request"), \
            patch("scripts.v2.planner.llm_intent.classify_and_extract") as classify, \
            patch("scripts.v2.planner.llm_planner.plan_query") as planner:
        assert rag_v2.ask(q)["answer"] == p.clarify_question
        events = list(rag_v2.ask_stream(q))
        assert any(ev.get("text") == p.clarify_question for ev in events)
        classify.assert_not_called()
        planner.assert_not_called()


@pytest.mark.parametrize("q", [
    "Recommend books only in English or only in French.",
    "Recommend books only in English and only in English.",
    "Посоветуй книги только на английском и только французских авторов",
])
def test_alternatives_repetition_and_origin_are_not_conflicts(q):
    assert not _plan(q).authoritative_clarify


def test_author_with_two_geotags_and_incomplete_catalogue():
    metadata = pd.DataFrame([
        (None, "No ID", "A", "['en']", 300),
        ("PG1", "One", "A", "['en']", 200),
        ("PG1", "One", "A", "['en']", 200),
        ("PG2", "Deux", "A", "['fr']", 180),
        ("PG3", "Three", "B", "['en']", 150),
        ("PG4", "Four", "B", "['en']", None),
    ], columns=["id", "title", "author", "language", "downloads"])
    geo = pd.DataFrame([("A", "GB"), ("A", "US"), ("B", "GB")],
                       columns=["author", "country_code"])
    with patch("scripts.rag_tools._metadata_df", return_value=metadata), \
            patch("scripts.rag_tools._authors_geo_df", return_value=geo):
        assert [r["id"] for r in top_books_by_country("GB", 2).data["top"]] == ["PG1", "PG3"]
        assert [r["id"] for r in top_books_by_country("GB").data["top"]] == ["PG1", "PG3"]
        assert [r["id"] for r in top_books_by_country("US", lang="fr").data["top"]] == ["PG2"]


@pytest.mark.parametrize("first,query,level", [
    ((READ,), COUNTRY, "B1"),
    ((READ, COUNTRY), "Теперь B2", "B2"),
    ((READ.replace("B1", "C1"),), "А теперь только британских", "C1"),
    ((READ, COUNTRY, "Теперь B2"), "А теперь только британских", "B2"),
])
def test_correction_chain_stays_with_last_reading_request(first, query, level):
    prior = _history(*first)
    merged = history.merge_with_history(entities.extract(query), prior, query)
    assert (merged.cefr, merged.country, merged.lang_hint) == (level, "GB", "en")
    assert history.infer_followup_intent(query, prior) == "learning_books"
    unrelated = history.merge_with_history(
        entities.extract(query), _history(*first, "Кто ты?"), query)
    assert not (unrelated.country == "GB" and unrelated.cefr == level)


@pytest.mark.parametrize("prior,q,tool,args", [
    (("самые частотные слова в Dracula",), "а в Frankenstein?",
     "top_ngrams_by_book", {"pg_id": "PG84", "n": 1}),
    ((READ, COUNTRY), "Теперь B2", "top_books_by_country", {"country": "GB", "lang": "en", "top": 10}),
    ((VOCAB,), "А существительные?", "affinity_by_book", {"pg_id": "PG174", "pos_filter": ["NOUN"]}),
])
def test_short_corrections_use_rule_path_in_both_engines(prior, q, tool, args):
    def dispatch(name, actual, **kwargs):
        assert name == tool and args.items() <= actual.items()
        return ToolResult.success(name, {"top": []}, query=actual)

    with patch("scripts.v2.planner.llm_intent.classify_and_extract", return_value=None) as classify, \
            patch("scripts.v2.planner.llm_planner.plan_query", return_value=None) as llm, \
            patch("scripts.v2.tool_registry.dispatch", side_effect=dispatch) as run, \
            patch.object(router, "dispatch", run), \
            patch.object(rag_v2.obs_mod, "log_request"), \
            patch.object(rag_v2, "_dispatch_render", return_value=("ok", {"deterministic": True})):
        list(rag_v2.ask_stream(q, history=_history(*prior), skip_render=True))
        rag_v2.ask(q, history=_history(*prior))
    classify.assert_not_called()
    llm.assert_not_called()
    assert run.call_count == 2
    for call in run.call_args_list:
        assert call.args[0] == tool and args.items() <= call.args[1].items()


def test_unquoted_title_and_generic_period():
    p = _plan(VOCAB)
    assert p.intent == "book_vocab" and p.steps[0].args["pos_filter"] == ["ADJ"]
    assert p.steps[0].args["pg_id"] == "PG174"
    assert _plan("Какие слова характерны для XIX века?").intent == "period_vocab"


def test_decade_granularity():
    step = _plan("Как менялась частота слова blood по десятилетиям?").steps[0]
    assert step.tool == "word_freq_timeline"
    assert step.args == {"word": "blood", "bucket_years": 10}


@pytest.mark.parametrize("q", [
    "Покажи примеры слова blood в “Дракуле”", "Покажи примеры слова blood в PG345",
    "Examples of blood in Dracula",
])
def test_edition_scoped_examples(q):
    p = _plan(q)
    assert p.intent == "word_contexts" and len(p.steps) == 1
    assert p.steps[0].args["query"] == "blood" and p.steps[0].args["pg_id"] == "PG345"


def test_unknown_edition_cannot_fall_through_to_global_examples():
    p = _plan("Покажи примеры слова blood в книге «The Nonexistent Notebook»")
    assert p.needs_clarify and p.authoritative_clarify and not p.steps


def test_scoped_contexts_are_verbatim_and_never_search_other_books():
    q = "Покажи примеры слова blood в “Дракуле”"
    p = _plan(q)
    text = "First blood. " + "A long walk. " * 30 + "Then more blood."
    db = sqlite3.connect(":memory:")
    db.row_factory = sqlite3.Row
    db.execute("CREATE TABLE documents (id TEXT PRIMARY KEY, text TEXT)")
    db.executemany("INSERT INTO documents VALUES (?, ?)", [
        ("PG345", text), ("PG999", "Unrelated blood, blood, blood."),
    ])
    try:
        with patch("scripts.v2.tools.search.lexical._connect", return_value=db), \
                patch("scripts.v2.tools.search.lexical._title_lookup",
                      return_value={"PG345": {"title": "Dracula"}}), \
                patch.object(hybrid, "dispatch") as other:
            r = hybrid.hybrid_search("blood", pg_id="PG345")
            assert r.ok and len(r.data["matches"]) == 2
            assert all(m["pg_id"] == "PG345" and m["snippet"] in text for m in r.data["matches"])
            answer = render_evidence(p, [r])
            assert "Dracula" in answer and "First blood" in answer and "Then more blood" in answer
            r.data["matches"][0]["pg_id"] = "PG999"
            assert "First blood" not in render_evidence(p, [r])
            assert not hybrid.hybrid_search("blood", pg_id="PG404").ok
            assert not hybrid.hybrid_search("blood", pg_id="").ok
            missing = hybrid.hybrid_search("unrelated", pg_id="PG345")
            assert missing.ok and not missing.data["matches"]
            other.assert_not_called()
    finally:
        db.close()


def test_rrf_titles_and_snippets_match_best_rank_and_stable_ties():
    first = {"metadata": {"pg_id": "PG3", "title": "best"}, "text": "first"}
    lex = [{"id": "PG2", "snippet": "correct"}, {"id": "PG2", "snippet": "last"}]
    sem = [first, {"pg_id": "PG3", "title": "last", "text": "last"}]
    with patch.object(hybrid, "dispatch", side_effect=[
        ToolResult.success("lexical_search", {"matches": lex}),
        ToolResult.success("semantic_search", {"results": sem}),
    ]):
        rows = hybrid.hybrid_search("fog").data["matches"]
    assert [(r["pg_id"], r["snippet"]) for r in rows] == [("PG2", "correct"), ("PG3", "first")]
    assert rows[1]["title"] == "best" and "pg_id" not in first


def test_filters_run_before_top_k_on_both_retrievers():
    lex = [{"id": "PG1", "author": "Wrong"}, {"id": "PG2", "author": "Right"},
           {"id": "PG3", "author": "Right"}]
    with patch.object(hybrid, "dispatch", side_effect=[
        ToolResult.success("lexical_search", {"matches": lex}),
        ToolResult.success("semantic_search", {"results": []}),
    ]), patch("scripts.v2.tools.search.lexical._title_lookup", return_value={
        "PG1": {"language": "en"}, "PG2": {"language": "fr"}, "PG3": {"language": "en"},
    }):
        rows = hybrid.hybrid_search("fog", lang="en", author_filter="^Right", k=1).data["matches"]
    assert [r["pg_id"] for r in rows] == ["PG3"]


def test_rank_injection_and_render_skip_unidentified_and_repeated_editions():
    p = _plan("Что почитать на уровне B1?")
    book = {"id": "PG3", "title": "Three", "author": "A", "downloads": 12}
    pool = ToolResult.success("top_books_by_downloads", {
        "lang": "en", "top": [book, {**book, "id": None}, book, {**book, "id": " "}]
    }, query=p.steps[0].args)
    calls = [router._inject({}, [pool], [0], step.inject_result_as) for step in p.steps[1:]]
    assert calls == [{"pg_id": "PG3"}] + [None] * 9
    score = ToolResult.success("book_readability", {
        "pg_id": "PG3", "cefr_heuristic": "B1", "flesch_reading_ease": 71.2
    }, query={"pg_id": "PG3"})
    text = render_evidence(p, [pool, score])
    assert text.count("| Three |") == 1 and "пропущены" in text
    assert "71.2 | **Рекомендую**" in text


@pytest.mark.parametrize("q,sentence", [
    ("Что значит bank в предложении The boat reached the bank?", "The boat reached the bank"),
    ("Что значит «bank» в предложении «I deposited money at the bank»?", "I deposited money at the bank"),
    ("What does bank mean in the sentence “The boat reached the bank”?", "The boat reached the bank"),
])
def test_sentence_is_annotation_context_not_a_book(q, sentence):
    p = _plan(q)
    assert p.intent == "word_contexts" and p.entities.word == "bank"
    assert not p.entities.book_title and not p.entities.book_id
    annotations = [s for s in p.steps if s.tool == "enrich_word"]
    assert len(annotations) == 1 and annotations[0].args["contexts"] == [sentence]
    assert not annotations[0].optional


def test_unsupported_word_does_not_use_a_semantic_neighbour_as_proof():
    p = _plan("Что значит blorfliking?")
    results = [
        ToolResult.success("hybrid_search", {"matches": [{"snippet": "Nothing in common."}]}),
        ToolResult.success("enrich_word", {"translation_ru": "Выдумка"}),
        ToolResult.fail("word_etymology", "not_found", "not found"),
    ]
    text = render_evidence(p, results)
    assert "подтвердить" in text and "Выдумка" not in text
    # The budget may expire before either optional lookup.
    assert render_evidence(p, results[:1]) == text
    assert render_evidence(p, results[:2]) == text
    results[0].data["matches"][0]["snippet"] = "One blorfliking."
    assert render_evidence(p, results) is None
    assert render_evidence(p, results[:2]) is None


@pytest.mark.parametrize("sentence,meaning", [
    ("The boat reached the bank", "берег"),
    ("I deposited money at the bank", "банк"),
])
def test_show_only_the_generated_meaning_for_the_supplied_sentence(sentence, meaning):
    p = _plan(f"Что значит bank в предложении {sentence}?")
    answer = render_evidence(p, [ToolResult.success(
        "enrich_word", {"translation_ru": meaning}, query={"word": "bank"},
    )])
    assert f"«{meaning}»" in answer and "модель" in answer
    failed = ToolResult.fail("enrich_word", "timeout", "private")
    assert "подтвердить" in render_evidence(p, [failed])

def test_named_book_pivot_is_limited_to_direct_frequency_followups():
    prior = "самые частотные слова в Dracula"
    assert history.scope_correction("а в Frankenstein?", _history(prior, "Кто ты?")) is None
    assert history.scope_correction("а в Frankenstein какие глаголы?", _history(prior)) is None
    assert history.scope_correction("а в Zzxx?", _history(prior)) is None
