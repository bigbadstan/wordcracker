"""Regression checks from natural reading requests, including a correction turn."""
from unittest.mock import patch

import pandas as pd
import pytest

from scripts.v2.planner import entities, history, intent, plan, router
from scripts.v2.tools.books import top_books


FIRST = "Что можно почитать с уровнем B1 английского языка?"
CORRECTION = "Нет, именно книги британских авторов."
HISTORY = [{"role": "user", "content": FIRST},
           {"role": "assistant", "content": "Вот слова уровня B2 из корпуса."}]


def _plan(question, prior=None):
    label = intent.classify(question).label
    extracted = history.merge_with_history(entities.extract(question), prior, question)
    if label == "clarify":
        label = history.infer_followup_intent(question, prior) or label
    return plan.build(label, extracted)


@pytest.mark.parametrize("question", [
    FIRST, "У меня уровень B1 английского, что мне почитать?",
    "Что стоит читать на B1?", "What can I read at B1 level?",
    "What should I read at B1 English level?",
])
def test_reading_not_vocabulary(question):
    p = _plan(question)
    assert p.intent == "learning_books"
    assert p.entities.country is None
    assert p.steps[0].tool == "top_books_by_downloads"
    assert p.steps[0].args == {"top": 10, "for_reading": True, "lang": "en"}
    assert [s.tool for s in p.steps[1:]] == ["book_readability"] * 10
    assert "уровень B1" in " ".join(p.render_notes)


def test_correction_keeps_exact_level_and_language_without_model():
    # The short correction must not be intercepted by the v4 model-first path.
    assert not history._looks_like_followup(CORRECTION)
    p = _plan(CORRECTION, HISTORY)
    assert p.intent == "learning_books"
    assert p.entities.cefr == "B1"
    assert p.entities.lang_hint == "en"
    assert p.steps[0].tool == "top_books_by_country"
    assert p.steps[0].args == {"country": "GB", "lang": "en", "top": 10, "for_reading": True}
    assert "уровень B1" in " ".join(p.render_notes)
    assert "GB" in " ".join(p.render_notes)
    assert p.steps[1].inject_result_as == "pg_id@0"


def test_correction_uses_explicit_new_level_over_prior():
    p = _plan("нет, именно книги американских авторов для B2", HISTORY)
    assert p.intent == "learning_books"
    assert p.entities.cefr == "B2"
    assert p.steps[0].args["country"] == "US"


def test_correction_does_not_revive_old_topic():
    unrelated = HISTORY + [{"role": "user", "content": "Этимология слова wind"}]
    assert _plan(CORRECTION, unrelated).intent != "learning_books"
    assert _plan("слова уровня B2 из Dracula", HISTORY).intent == "learning"
    assert _plan("самые популярные книги", HISTORY).intent == "book_recommendation"
    assert _plan("что почитать после Dracula", HISTORY).intent == "book_similar"


def test_country_is_separate_from_study_language():
    assert entities.extract("учу английский, с чего начать?").country is None
    assert entities.extract("easy books for English learners").country is None
    assert entities.extract("книги авторов из США на английском").lang_hint == "en"
    assert entities.extract("книги авторов из США на английском").country == "US"
    assert entities.extract("книги американских авторов на английском").country == "US"
    assert entities.extract("книги английских авторов").country == "GB"


@pytest.mark.parametrize("question,country,lang", [
    ("Топ-3 книг на французском языке", None, "fr"),
    ("Top 5 English books", None, "en"),
    ("Топ-3 книг американских авторов на немецком", "US", "de"),
    ("Top 5 books by British authors in Spanish", "GB", "es"),
])
def test_explicit_language_and_author_country_are_independent(question, country, lang):
    args = _plan(question).steps[0].args
    assert args.get("country") == country
    assert args["lang"] == lang


def test_geo_selection_precedes_ranking_and_passes_real_pg_id():
    # Real _select_books and _lang_mask, only the two CSV loaders are replaced.
    metadata = pd.DataFrame([
        ("PG10", "First", "A, Bob", "['en']", 999),
        ("PG20", "Second", "B, Ben", "['fr']", 888),
        ("PG30", "Third", "C, Tim", "['en']", 10),
        ("PG40", "Fourth", "B, Ben", "['en']", 20),
        ("PG50", "Absent", "Unknown", "['en']", 9999),
    ], columns=["id", "title", "author", "language", "downloads"])
    geo = pd.DataFrame([("A, Bob", "US"), ("B, Ben", "GB"), ("C, Tim", "GB")],
                       columns=["author", "country_code"])
    with patch("scripts.rag_tools._metadata_df", return_value=metadata), \
            patch("scripts.rag_tools._authors_geo_df", return_value=geo):
        r = top_books.top_books_by_country("GB", top=1)
        assert r.ok
        assert r.data["top"] == [
            {"id": "PG40", "title": "Fourth", "author": "B, Ben", "downloads": 20}
        ]
        assert router._inject({}, [r], [0], "pg_id@0") == {"pg_id": "PG40"}
        assert router._inject({}, [r], [0], "pg_id@1") is None
        r = top_books.top_books_by_country("GB", author_regex="^C,")
        assert [x["id"] for x in r.data["top"]] == ["PG30"]
    with patch("scripts.rag_tools._authors_geo_df", return_value=None):
        missing = top_books.top_books_by_country("GB")
        assert not missing.ok
        assert missing.error.type == "not_found"


@pytest.mark.parametrize("question,n", [
    ("Самая популярная книга Диккенса", 1),
    ("Топ-3 книг Диккенса по скачиваниям", 3),
    ("Топ 3 книги Диккенса", 3),
    ("Назови три самые популярные книги Диккенса", 3),
    ("Покажи 5 самых скачиваемых книг Диккенса", 5),
])
def test_author_survives_popularity_routing(question, n):
    p = _plan(question)
    assert p.steps[0].tool == "top_books_by_downloads"
    assert p.steps[0].args["author_regex"].startswith("^Dickens,")
    assert p.steps[0].args["top"] == n


def test_top_author_metric_unchanged():
    assert _plan("Топ-3 авторов по числу книг").steps[0].tool == "top_authors_by"
    assert _plan("Какие книги у Диккенса?").steps[0].tool == "author_metadata"
    assert _plan("Назови три самые популярные книги").steps[0].args["top"] == 3
    assert entities.extract("книги после 1900 года").top_n is None


@pytest.mark.parametrize("question,country,n", [
    ("Топ-5 книг британских авторов", "GB", 5),
    ("Топ 3 книг американских авторов на английском", "US", 3),
    ("Top 5 books by British authors", "GB", 5),
    ("Самая популярная книга британского автора", "GB", 1),
])
def test_books_are_not_authors(question, country, n):
    first = _plan(question).steps[0]
    assert first.tool == "top_books_by_country"
    assert first.args == {"country": country, "top": n, "lang": "en"}


def test_streamed_correction_uses_scoped_pool_and_skips_missing_ranks(tmp_path, monkeypatch):
    monkeypatch.setattr(top_books, "_TEXTS", tmp_path)
    (tmp_path / "pg20.txt").write_text("Readable edition.")
    from scripts.v2 import rag_v2
    from scripts.v2._types import ToolResult

    metadata = pd.DataFrame([
        ("PG10", "First", "A, Bob", "['en']", 999),
        ("PG20", "Second", "B, Ben", "['en']", 12),
    ], columns=["id", "title", "author", "language", "downloads"])
    geo = pd.DataFrame([("A, Bob", "US"), ("B, Ben", "GB")],
                       columns=["author", "country_code"])

    def run(tool, args, **kwargs):
        if tool == "top_books_by_country":
            return top_books.top_books_by_country(**args)
        assert tool == "book_readability"
        assert args == {"pg_id": "PG20"}
        return ToolResult.success(tool=tool, data={"pg_id": "PG20"})

    with patch("scripts.rag_tools._metadata_df", return_value=metadata), \
            patch("scripts.rag_tools._authors_geo_df", return_value=geo), \
            patch("scripts.v2.planner.llm_intent.classify_and_extract") as classify, \
            patch("scripts.v2.planner.llm_planner.plan_query") as llm, \
            patch("scripts.v2.tool_registry.dispatch", side_effect=run), \
            patch.object(rag_v2.obs_mod, "log_request"):
        events = list(rag_v2.ask_stream(CORRECTION, history=HISTORY, skip_render=True))
    assert events[-1]["intent"] == "learning_books"
    assert [ev["name"] for ev in events if ev["event"] == "tool_call"] == [
        "top_books_by_country", "book_readability"
    ]
    assert sum(ev["event"] == "tool_skip" for ev in events) == 9
    llm.assert_not_called()
    classify.assert_not_called()


@pytest.mark.parametrize("question", [
    "Как менялась частота слова wind в XIX веке?",
    "Покажи динамику частоты слова «wind» в XIX веке.",
    "How did the frequency of the word wind change in the 19th century?",
    "Как менялась частота слова wind после 1900?",
])
def test_specific_word_wins_over_period_vocab(question):
    p = _plan(question)
    assert p.steps[0].tool == "word_freq_timeline"
    assert p.steps[0].args["word"] == "wind"


def test_generic_period_words_keep_their_route():
    assert _plan("Какие слова чаще всего встречались в XIX веке?").intent == "period_vocab"
    assert _plan("Какие слова исчезли после 1900?").steps[0].tool == "words_disappearing_after"
