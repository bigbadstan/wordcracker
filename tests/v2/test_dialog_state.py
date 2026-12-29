"""End-to-end plans for typed results, consecutive edits and topic boundaries."""
from unittest.mock import patch

import pytest

from scripts.v2._types import ToolResult
from scripts.v2.evidence_render import render_evidence
from scripts.v2.planner.followups import resolve
from scripts.v2.rag_v2 import _review_render
from scripts.v2.tools.words import usage


def history(*items):
    return [m for q in items for m in (
        {"role": "user", "content": q}, {"role": "assistant", "content": "OK"})]


def words(*items):
    text = "| Слово | G² |\n| --- | --- |\n" + "".join(f"| {w} | 3 |\n" for w in items)
    return [{"role": "assistant", "content": text}]


def test_list_scope_is_exact_and_dates_are_separate():
    terms = "sea shore mist island land water bird hill snow gull wave sky river storm ocean star".split()
    q = "какие из этих слов активно используются сейчас?"
    p = resolve(q, words(*terms))
    assert len(p.steps) == 1 and p.steps[0].tool == "word_usage_reference"
    assert p.steps[0].args["words"] == terms
    with patch.object(usage, "_lookup", return_value=4.21):
        result = usage.word_usage_reference(terms)
    text = render_evidence(p, [result])
    assert "2021" in text and "16 из 16" in text
    nxt = resolve("А если только по книгам за 2000–2024 годы?", [{"role": "assistant", "content": text}])
    assert len(nxt.steps) == 1 and nxt.steps[0].tool == "word_freq_timelines"
    assert nxt.steps[0].args == dict(words=terms, basis="auto", bucket_years=25,
                                     year_from=2000, year_to=2024)
    pub = resolve("Only books published between 1801 and 1917?", words("shore"))
    assert pub.steps[0].args["basis"] == "pub_year"


@pytest.mark.parametrize("text", [
    "A book", "| Title | Year |\n| --- | --- |\n| Night | 1910 |",
    "| Word | Number |\n| --- | --- |\n| sea | 1 |\n| not a word | 2 |",
    "| Word | x |\n| --- | --- |\n| sea | 1 |\n| Word | y |\n| --- | --- |\n| sky | 2 |",
])
def test_no_stale_or_untyped_lists(text):
    p = resolve("Which of these words are still in common use today?",
                words("sun") + history("Кто ты?")[:1] + [{"role": "assistant", "content": text}])
    assert p.authoritative_clarify and not p.steps and "list" in p.clarify_question


def test_no_silent_truncation():
    items = ["term" + chr(i//26 + 97) + chr(i%26 + 97) for i in range(51)]
    assert resolve("Какие из них сейчас в ходу?", words(*items)).authoritative_clarify
    from scripts.v2.planner import plan, entities
    p = plan.build("word_timeline", entities.extract("timeline " + "+".join(items)))
    assert p.authoritative_clarify and not p.steps


@pytest.mark.parametrize("q", ["Используется ли слово artistic сейчас?", "Is the word artistic still common?"])
def test_single_usage_keeps_cutoff_and_threshold_after_audit(q, monkeypatch):
    p = resolve(q, [])
    assert p.steps[0].args["words"] == ["artistic"]
    monkeypatch.setattr(usage, "_lookup", lambda w: 4.17)
    r = usage.word_usage_reference(**p.steps[0].args)
    text = render_evidence(p, [r])
    answer, _, audit, *_ = _review_render(text, [r], p.intent, "", {"deterministic": True})
    assert text == answer and not audit.has_issues()
    assert all(s in text for s in ("2021", "10", "artistic", "14.8", "CC BY-SA"))
    r.data["estimates"].clear()
    assert "wordfreq" not in render_evidence(p, [r])


def test_missing_reference_is_not_zero_or_historical_evidence(monkeypatch):
    monkeypatch.setattr(usage, "_lookup", lambda w: {"sky": 4, "sea": 3.99, "zzz": 0}[w])
    p = resolve("Какие из этих слов актуальны сегодня?", words("sky", "sea", "zzz"))
    r = usage.word_usage_reference(**p.steps[0].args)
    assert [v["usage"] for v in r.data["estimates"]] == ["common", "less_frequent", "unknown"]
    assert r.data["estimates"][2]["per_million"] is None
    assert "1 из 3" in render_evidence(p, [r])
    with patch.object(usage, "_lookup", side_effect=ImportError):
        failed = usage.word_usage_reference(**p.steps[0].args)
    assert not failed.ok and "недостаточно" in render_evidence(p, [failed])


def test_reading_keeps_all_edits_but_resets_on_topic_change():
    h = history("Recommend books in English for B2 without archaic words",
                "Only British authors", "Now B1", "Show the top 5")
    p = resolve("А теперь американских", h)
    assert p.intent == "learning_books" and p.entities.top_n == 5
    assert p.entities.cefr == "B1" and p.entities.exclude_archaic
    assert p.steps[0].args["country"] == "US" and p.steps[0].args["lang"] == "en"
    h += history("Что значит bank в предложении The boat reached the bank?")
    assert resolve("А теперь только британских", h).authoritative_clarify
    assert resolve("Теперь B1", h) is None


def test_preserve_word_and_count_but_never_silently_reuse_an_unknown_edition():
    h = history("Покажи примеры слова rain в «Дракуле»", "Только 2 примера", "Теперь storm")
    p = resolve("А во Франкенштейне?", h)
    assert p.steps[0].args == {"pg_id": "PG84", "query": "storm", "k": 2}
    assert resolve("А теперь в книге «Unknown Book 99384»?", h).authoritative_clarify
    assert resolve("Какой возраст у автора?", h) is None


def test_scope_and_operation_are_independent():
    h = history("Какие прилагательные характерны для The Picture of Dorian Gray?",
                "А существительные?", "А глаголы?", "А теперь в «Дракуле»?")
    s = resolve("Покажи только 5", h).steps[0]
    assert s.tool == "affinity_by_book" and s.args["pg_id"] == "PG345"
    assert s.args["top"] == 5 and s.args["pos_filter"] == ["VERB"]
    h = history("Характерные прилагательные Уайльда", "А существительные?")
    s = resolve("А теперь у Диккенса?", h).steps[0]
    assert "Dickens" in s.args["author_regex"] and s.args["pos_filter"] == ["NOUN"]
    assert resolve("Какие слова характерны для Оскара Уайльда?", []).steps[0].tool == "affinity_by_author"
    h = history("Топ-5 книг Диккенса по скачиваниям")
    s = resolve("А теперь топ-3", h).steps[0]
    assert s.tool == "top_books_by_downloads" and s.args["top"] == 3 and "Dickens" in s.args["author_regex"]


def test_singular_frequency_includes_stopwords_and_retains_book_scope():
    h = history("Какое слово чаще всего используется в «Дракуле»?")
    p = resolve("А во Франкенштейне?", h)
    step, = p.steps
    assert step.tool == "top_ngrams_by_book" and step.args["top"] == 1
    data = dict(pg_id="PG84", n=1, book_tokens=1000, title="Frankenstein",
                unfiltered_top_one={"ngram": "the", "count": 101},
                top=[{"ngram": "night", "count": 5}])
    r = ToolResult.success(step.tool, data, query=step.args)
    text = render_evidence(p, [r])
    assert all(w in text for w in ("the", "101", "night", "стоп-слов", "PG84"))


def test_repeat_is_transparent_and_evicted_base_cannot_be_guessed():
    h = history("Покажи примеры слова rain в «Дракуле»", "Только 2 примера", "Повтори")
    assert resolve("Теперь storm", h).steps[0].args == {"pg_id": "PG345", "query": "storm", "k": 2}
    h.extend(history(*(["Теперь night", "Теперь storm"] * 13)))
    assert resolve("Только 3 примера", h).authoritative_clarify
