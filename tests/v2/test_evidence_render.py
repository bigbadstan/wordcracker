"""Replay recorded keyness data through actual v2 wrappers and Markdown."""
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from scripts.v2 import cache, numeric_audit
from scripts.v2._types import ToolResult, ToolWarning
from scripts.v2.evidence_render import render_evidence
from scripts.v2.planner import entities, history, intent, plan
from scripts.v2.tools.authors.affinity import affinity_by_author, compare_authors
from scripts.v2.tools.books.affinity_book import affinity_by_book
from scripts.v2.tools.books.readability import book_readability
from scripts.v2.tools.books.top_books import top_books_by_downloads

_FIXTURES = Path(__file__).resolve().parents[2] / "scripts/v2/contracts/fixtures"


def _fixture(name):
    return json.loads((_FIXTURES / f"scripts.{name}.json").read_text(encoding="utf8"))


def _plan(question):
    return plan.build(intent.classify(question).label, entities.extract(question))


def _cached(r):
    return cache._from_payload(r.to_dict(), tool=r.tool, stale=False).with_cache_hit()


def _assert_audited(answer, results, p):
    records = [r.to_dict() for r in results]
    audit = numeric_audit.audit_numbers(answer, records, intent=p.intent)
    assert not audit.mismatches
    assert "ACTUAL COUNT" not in answer
    assert "renderer must" not in answer
    assert "None" not in answer


def _dorian():
    p = _plan('Какие прилагательные характерны для "The Picture of Dorian Gray"?')
    assert p.intent == "book_vocab"
    args = p.steps[0].args
    assert args["pos_filter"] == ["ADJ"] and args["pg_id"] == "PG174"
    # Subset of the real Dorian Gray recording also present in the live
    # adjective result. Don't run spaCy or make a model request in CI.
    raw = _fixture("learning_tools.affinity_by_book")
    raw["top"] = [r for r in raw["top"] if r["word"] in {"horrible", "wonderful", "hideous"}]
    raw["pos_filter"] = ["ADJ"]
    with patch("scripts.learning_tools.affinity_by_book", return_value=raw):
        return p, affinity_by_book(**args)


def test_dorian_adjectives_exact_counts_units_and_followup():
    p, r = _dorian()
    text = render_evidence(p, [r])
    assert "The Picture of Dorian Gray" in text and "ADJ" in text
    assert "3 из 30" in text and "rel_freq (×)" in text and "%" not in text
    assert "| horrible | 48 | 88437 | 195.08 | 4.302 | 19.71 |" in text
    assert history._extract_table_column1(text) == ["horrible", "wonderful", "hideous"]
    assert render_evidence(p, [_cached(r)]) == text
    _assert_audited(text, [r], p)


def test_author_table_keeps_rows_and_partial_filter_disclosure_in_english():
    p = _plan("signature words of Jane Austen")
    with patch("scripts.rag_tools.affinity_by_author", return_value=_fixture("rag_tools.affinity_by_author")):
        r = affinity_by_author(**p.steps[0].args)
    r.data["clean"] = False
    text = render_evidence(p, [r])
    assert "Austen" in text and "proper names" in text
    assert "| think | 2157 | 2022474 | 1593.09 | 1.446 | 2.72 |" in text
    assert render_evidence(p, [_cached(r)]) == text
    _assert_audited(text, [r], p)


@pytest.mark.parametrize("question,pos,authors", [
    ("сравни фирменные прилагательные Уайльда и Шоу", "ADJ", ["^Wilde, Oscar$", "^Shaw, Bernard$"]),
    ("compare signature nouns of Poe and Lovecraft", "NOUN", ["^Poe,", "^Lovecraft,"]),
])
def test_compare_keeps_pos_on_both_sides(question, pos, authors):
    p = _plan(question)
    assert p.intent == "author_compare"
    assert [s.args["author_regex"] for s in p.steps] == authors
    assert all(s.optional and s.tool == "affinity_by_author" and s.args["pos_filter"] == [pos]
               for s in p.steps)
    assert _plan("compare Wilde and Shaw").steps[-1].tool == "compare_authors"


def test_compare_adj_keeps_valid_side_on_failure_or_disagreement():
    p = _plan("сравни фирменные прилагательные Уайльда и Шоу")
    results = []
    for step, word in zip(p.steps, ("wonderful", "horrible"), strict=True):
        raw = _fixture("rag_tools.affinity_by_author")
        raw.update(author_regex=step.args["author_regex"], pos_filter=["ADJ"],
                   top=[dict(raw["top"][0], word=word)])
        with patch("scripts.rag_tools.affinity_by_author", return_value=raw):
            results.append(affinity_by_author(**step.args))
    a, b = results
    text = render_evidence(p, [_cached(b), _cached(a)])
    assert text.index("Wilde, Oscar") < text.index("| wonderful |") < text.index("Shaw, Bernard") < text.index("| horrible |")
    assert "нет общих слов" in text and "ADJ" in text
    _assert_audited(text, results, p)
    failed = ToolResult.fail(tool=a.tool, query=a.query, err_type="internal", message="private")
    a.data["pos_filter"] = ["NOUN"]
    for subset in ([failed, b], [b], [a, b], [a, a, b]):
        text = render_evidence(p, subset)
        assert "Wilde, Oscar" in text and "Не удалось" in text
        assert "Shaw, Bernard" in text and "| horrible |" in text
        assert "wonderful" not in text and "private" not in text and "общих слов" not in text


def test_affinity_legacy_csv_reuse_requires_matching_selector(tmp_path, monkeypatch):
    from scripts import rag_tools
    monkeypatch.setattr(rag_tools, "DERIVED_DIR", tmp_path)
    assert rag_tools._slug("^Wilde,") == "wilde"
    assert rag_tools._slug("^Wilde, Oscar$") != rag_tools._slug("^Wilde, Percival$") != "wilde"
    (tmp_path / "wilde_affinity_meta.json").write_text(
        json.dumps({"author_pattern": "^Wilde, Oscar$", "lang": "en"}), encoding="utf8")
    assert rag_tools._slug("^Wilde, Oscar$") == "wilde"
    assert rag_tools._slug("^Wilde,") != "wilde"
    assert rag_tools._slug("^Wilde, Percival$") != "wilde"


def test_compare_all_rows_survive_including_end_of_second_author():
    raw = _fixture("rag_tools.compare_authors")
    selectors = [raw[side]["regex"] for side in ("author1", "author2")]
    args = dict(author1_regex=selectors[0], author2_regex=selectors[1], min_corpus_count=500)
    p = plan.QueryPlan("author_compare", entities.Entities(),
                       [plan.PlanStep(tool="compare_authors", args=args)])
    with patch("scripts.rag_tools.compare_authors", return_value=raw):
        r = compare_authors(**args)
    q = "Compare Austen and Wilde"
    text = render_evidence(p, [r], question=q)
    assert "Shared words" in text and "0.0038" in text
    assert "### Austen" in text and "### Wilde, Oscar" in text
    for side in ("top_unique_a", "top_unique_b"):
        for row in r.data[side]:
            assert f'| {row["word"]} | {row["author_count"]} |' in text
    assert "| play |" in text
    assert render_evidence(p, [_cached(r)], question=q) == text
    _assert_audited(text, [r], p)


def test_compare_discloses_the_actual_english_sample_per_author(tmp_path):
    raw = _fixture("rag_tools.compare_authors")
    first, second = raw["author1"], raw["author2"]
    for author, matched, used in [(first, 15, 9), (second, 4, 4)]:
        (tmp_path / f"{author['slug']}_affinity_meta.json").write_text(json.dumps({
            "author_pattern": author["regex"], "lang": "en",
            "books_matched": matched, "books_aggregated": used,
        }), encoding="utf-8")
    args = dict(author1_regex=first["regex"], author2_regex=second["regex"])
    p = plan.QueryPlan("author_compare", entities.Entities(),
                       [plan.PlanStep(tool="compare_authors", args=args)])
    with patch("scripts.rag_tools.DERIVED_DIR", tmp_path), \
            patch("scripts.rag_tools.compare_authors", return_value=raw):
        result = compare_authors(**args)
    text = render_evidence(p, [result], question="Сравни авторов")
    assert "9 из 15" in text and "4 из 4" in text and "SPGC" in text
    assert render_evidence(p, [_cached(result)], question="Сравни авторов") == text
    _assert_audited(text, [result], p)


def test_poe_lovecraft_planner_with_one_empty_side():
    p = _plan("Сравни стиль По и Лавкрафта")
    assert [s.tool for s in p.steps] == ["author_metadata", "author_metadata", "compare_authors"]
    a, b, comp = p.steps
    assert [a.args["author_regex"], b.args["author_regex"]] == ["^Poe,", "^Lovecraft,"]
    # Recorded Poe row from the truncated answer. Simulate a genuinely
    # unavailable second list, which must not imply a stylistic distance.
    raw = {
        "author1": {"regex": "^Poe,", "slug": "poe", "top_unique": [
            {"word": "nevermore", "author_count": 119, "corpus_count": 2503,
             "g2": 1011.31, "log_ratio": 7.601, "rel_freq": 184.92, "affinity": 184.92}]},
        "author2": {"regex": "^Lovecraft,", "slug": "lovecraft", "top_unique": []},
        "shared_high_affinity": [], "cosine_similarity": 0.0, "min_corpus_count": 2000,
    }
    with patch("scripts.rag_tools.compare_authors", return_value=raw):
        r = compare_authors(**comp.args)
    probes = [ToolResult.success(s.tool, {"authors_matched": [name]}, query=s.args)
              for s, name in [(a, "Poe, Edgar Allan"), (b, "Lovecraft, H. P.")]]
    results = probes + [r]
    text = render_evidence(p, results)
    assert "### Poe, Edgar Allan" in text and "nevermore" in text
    assert "### Lovecraft, H. P." in text and "не найдено" in text
    assert "Косинус" not in text and "2000" in text
    assert text.count("выборки SPGC") == 2
    assert render_evidence(p, [_cached(t) for t in results]) == text
    _assert_audited(text, results, p)


@pytest.mark.parametrize("kind", ["mixed", "notes", "warning", "metric", "count", "upload", "pos"])
def test_dont_discard_constraints_or_partially_render_unknown_payloads(kind):
    p, r = _dorian()
    results = [r]
    if kind == "mixed":
        results.append(ToolResult.success("enrich_word", {}))
    elif kind == "notes":
        p.render_notes.append("limitation")
    elif kind == "warning":
        r.warnings.append(ToolWarning("stale_cache", "outdated"))
    elif kind == "metric":
        r.data["top"][-1]["g2"] = float("nan")
    elif kind == "count":
        r.data["top_returned"] = 0
    elif kind == "upload":
        r.data["pg_id"] = r.query["pg_id"] = "U10"
    elif kind == "pos":
        r.data["pos_filter"] = None
    assert render_evidence(p, results) is None


def _ranked(p, rows):
    step = p.steps[0]
    data = {"top_n": step.args["top"], "lang": step.args["lang"],
            "author_regex": step.args.get("author_regex"), "top": rows}
    if "country" in step.args:
        data["country"] = step.args["country"]
    return ToolResult.success(step.tool, data, query=step.args)


def _score(pg, level, ease):
    return ToolResult.success("book_readability",
                              {"pg_id": pg, "cefr_heuristic": level, "flesch_reading_ease": ease},
                              query={"pg_id": pg})


def test_english_b1_reading_is_books_sorted_by_ease_and_joined_by_id():
    p = _plan("Что мне почитать на уровне B1?")
    assert p.intent == "learning_books" and not p.entities.country
    corpus = _fixture("rag_tools.top_books_by_downloads")
    pool = _ranked(p, corpus["top"])
    with patch("scripts.rag_tools.book_readability",
               return_value=_fixture("rag_tools.book_readability")):
        pride = book_readability("PG1342")
    # Results come out of order. Synthetic scores exercise a boundary,
    # an exact match, a timeout and an unrelated ID in a partial pool.
    results = [pool, pride, _score("PG67979", "B1-B2", 64.0),
               _score("PG64317", "B1", 73.2),
               ToolResult.fail("book_readability", "timeout", "timeout", query={"pg_id": "PG58031"}),
               _score("PG99999", "B1", 79.7)]
    text = render_evidence(p, results)
    assert "B1" in text and "Начните с **The Great Gatsby**" in text
    assert "73.2 | **Рекомендую**" in text and "64.0 | Соседний уровень" in text
    assert "Pride and Prejudice | Austen, Jane | 31755 | B2 | 58.8 | Другой уровень" in text
    assert text.count("Нет оценки") == 2 and "79.7" not in text
    assert text.index("73.2") < text.index("64.0") < text.index("58.8")
    assert text.count("**Рекомендую**") == 1
    assert render_evidence(p, [_cached(r) for r in results]) == text
    _assert_audited(text, results, p)


@pytest.mark.parametrize("q", [
    "Посоветуй книги на английском B2 без архаизмов",
    "Пoсоветуй книги на английском B2 без архаизмов",  # Latin o
    "Книги на английском B2 без «архаизмов»",
    "Посоветуй книги на английском B2 без архаичных слов",
    "Посоветуй книги на английском B2, не содержащие архаизмов",
    "Recommend books in English for B2 without archaic words",
    "Recommend books in English for B2 without “archaisms”",
])
def test_reading_exclusion_is_disclosed_on_repeat(q):
    p = _plan(q)
    assert p.intent == "learning_books" and p.entities.exclude_archaic
    assert p.steps[0].args == {"lang": "en", "top": 10, "for_reading": True}
    pool = _ranked(p, [{"id": "PG1", "title": "Book", "author": "Author", "downloads": 20}])
    score = _score("PG1", "B2", 58.0)
    answer = render_evidence(p, [pool, score])
    assert "B2" in answer and "Book" in answer
    assert ("Archaic words were not checked" if q.startswith("Recommend") else
            "Архаизмы отдельно по словам не проверялись") in answer
    assert render_evidence(_plan(q), [_cached(pool), _cached(score)]) == answer


def test_reading_disclosure_survives_each_case_sensitive_probe():
    # Exercise the live client's literal-match contract on cold and cached rows.
    from scripts.predeploy_probe_suite import evaluate_probe
    q = "что почитать на B2 без архаизмов"
    plan = _plan(q)
    pool = _ranked(plan, [{"id": "PG1", "title": "Book", "author": "Author", "downloads": 20}])
    score = _score("PG1", "B2", 58.0)
    probe = {"pass_when": [{"kind": "contains", "field": "answer", "value": "архаизм"}]}
    for i in range(3):
        data = [_cached(pool), _cached(score)] if i else [pool, score]
        answer = render_evidence(_plan(q), data)
        ok, reasons = evaluate_probe(probe, [], {"answer": answer}, 0, None)
        assert ok, reasons
        assert "C2+" in answer and "не проверялись" in answer


def test_reading_missing_scores_duplicates_and_mismatches_stay_unknown():
    p = _plan("что почитать на B2 без архаизмов")
    pool = _ranked(p, _fixture("rag_tools.top_books_by_downloads")["top"])
    conflict = _score("PG67979", "B2", 58.0)
    conflict.query["pg_id"] = "PG58031"
    results = [pool, _score("PG64317", "B2", 50.0), _score("PG64317", "B2", 51.0),
               conflict, _score("PG1342", None, 58.8)]
    answer = render_evidence(p, results)
    assert "не удалось" in answer and "Архаизмы" in answer
    assert answer.count("Нет оценки") == 5
    assert "Рекомендую" not in answer
    _assert_audited(answer, results, p)


def test_country_slice_excludes_c2_plus_and_does_not_claim_a_word_scan():
    p = _plan("книги британских авторов на уровне B1 без архаизмов")
    assert p.steps[0].args["country"] == "GB"
    pool = _ranked(p, _fixture("rag_tools.top_books_by_downloads")["top"][-1:])
    results = [pool, _score("PG1342", "C2+ (academic / archaic)", 21.0)]
    text = render_evidence(p, results)
    assert "GB" in text and "разметк" in text
    assert "Архаизмы" in text and "Исключено" in text and "Рекомендую" not in text
    assert "исключённую категорию" in text
    _assert_audited(text, results, p)
    error = ToolResult.fail("top_books_by_country", "not_found", "no geo", query=p.steps[0].args)
    assert "Нет разметки" in render_evidence(p, [error])
    assert "не найдено" in render_evidence(p, [_ranked(p, [])])


def test_independent_scores_are_not_treated_as_joined_results():
    p = _plan("что почитать на B2")
    p.steps[1].depends_on = []
    pool = _ranked(p, _fixture("rag_tools.top_books_by_downloads")["top"])
    assert render_evidence(p, [pool, _score("PG1342", "B2", 58.8)]) is None


def test_ranked_books_preserve_language_author_and_actual_rows():
    p = _plan("Топ-3 книг Диккенса по скачиваниям")
    assert p.steps[0].args["author_regex"] == "^Dickens,"
    raw = {"author_regex": "^Dickens,", "lang": "en", "top_n": 3,
           "top": [{"id": "PG46", "author": "Dickens, Charles", "title": "A Christmas Carol",
                    "downloads": 1234}]}
    with patch("scripts.rag_tools.top_books_by_downloads", return_value=raw):
        r = top_books_by_downloads(**p.steps[0].args)
    text = render_evidence(p, [r])
    assert "| A Christmas Carol | Dickens, Charles | 1234 |" in text
    _assert_audited(text, [r], p)
    r.data["author_regex"] = None
    assert render_evidence(p, [r]) is None
