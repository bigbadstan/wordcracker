"""Single-author CEFR results stay within the requested, verified sample."""
from unittest.mock import patch

import pytest

from scripts.v2 import cache, numeric_audit
from scripts.v2._types import ToolResult
from scripts.v2.evidence_render import render_evidence
from scripts.v2.planner.entities import Entities
from scripts.v2.planner.plan import build
from scripts.v2.tools.books.readability import book_readability
from scripts.v2.tools.books.top_books import top_books_by_downloads


DOYLE = "Doyle, Arthur Conan"
SELECTOR = "^Doyle, Arthur Conan"


def _plan(selector=SELECTOR, **kw):
    e = Entities(author_regex=selector, cefr="B2", **kw)
    return build("learning_books", e)


def _book(i, title, author=DOYLE):
    return {"id": f"PG{i}", "title": title, "author": author, "downloads": 300 - i}


def _source(plan, *rows):
    step = plan.steps[0]
    args = step.args
    data = {"top": list(rows), "author_regex": args["author_regex"], "lang": args["lang"],
            "top_n": args["top"]}
    if "country" in args:
        data["country"] = args["country"]
    return ToolResult.success(step.tool, data, query=args.copy())


def _score(i, level, ease, author=DOYLE):
    pg = f"PG{i}"
    return ToolResult.success("book_readability", {
        "pg_id": pg, "id": pg, "author": author, "cefr_heuristic": level,
        "flesch_reading_ease": ease, "sampled_chars": 200000}, query={"pg_id": pg})


def _render(plan, results, q="Что почитать у Конан Дойла на B2?"):
    text = render_evidence(plan, results, question=q)
    assert text
    report = numeric_audit.audit_numbers(text, [r.to_dict() for r in results], intent=plan.intent)
    assert not report.mismatches, report.mismatches
    return text


def test_real_wrappers_use_planned_author_then_join_score_by_edition(tmp_path, monkeypatch):
    monkeypatch.setattr("scripts.v2.tools.books.top_books._TEXTS", tmp_path)
    for pg in ("pg1", "pg2"):
        (tmp_path / (pg + ".txt")).write_text("Sample")
    plan = _plan(top_n=1)
    top, *scores = plan.steps
    assert top.tool == "top_books_by_downloads" and top.args["author_regex"] == SELECTOR
    assert scores[0].inject_result_as == "pg_id@0"
    raw = _source(plan, _book(1, "Boundary"), _book(2, "Exact")).data
    with patch("scripts.rag_tools.top_books_by_downloads", return_value=raw):
        source = top_books_by_downloads(**top.args)
    with patch("scripts.rag_tools.book_readability", return_value=_score(2, "B2", 55.4).data), \
            patch("scripts.rag_tools._counts_path") as counts:
        counts.return_value.exists.return_value = False
        score = book_readability("PG2")
    results = [source, score, _score(1, "B1-B2", 65)]
    text = _render(plan, results)
    assert DOYLE in text.split("\n\n")[0]
    assert "Начните с **Exact**" in text and "точное совпадение" in text.lower()
    assert "Boundary" not in text and "Рекомендую" in text
    assert "примерная оценка" in text and "выборке" in text
    restored = [cache._from_payload(r.to_dict(), tool=r.tool, stale=False) for r in results]
    assert _render(plan, restored) == text


def test_boundary_and_easier_alternatives_are_not_exact_matches():
    plan = _plan()
    source = _source(plan, _book(1, "Easy"), _book(2, "Border"), _book(3, "Hard"))
    text = _render(plan, [source, _score(1, "B1", 72), _score(2, "B1-B2", 66), _score(3, "C1", 45)])
    assert "нет точного совпадения" in text and "Рекомендую" not in text
    assert "**Easy**" in text and "**Border**" in text
    assert "B1-B2 | 66 | Пограничный" in text and "B1 | 72 | Легче B2" in text
    assert "C1 | 45 | Сложнее B2" in text and "**Hard**" not in text


def test_nearest_easier_book_respects_requested_limit_and_language():
    plan = _plan(top_n=1)
    source = _source(plan, _book(1, "Simple"), _book(2, "Closer"))
    text = _render(plan, [source, _score(1, "A2 (very easy)", 83), _score(2, "B1", 73)],
                   "Doyle books for B2")
    assert "no exact match" in text.lower() and "Easier than B2" in text
    assert "**Closer**" in text and "Simple" not in text and "Recommended" not in text


@pytest.mark.parametrize("selector,author,score_author", [
    ("^Doyle, Arthur Conan$", "Arthur Conan Doyle", DOYLE),
    ("^Doyle,", DOYLE, "Arthur  Conan DOYLE"),
    ("^Doyle, Arthur", DOYLE, "Arthur Conan Doyle"),
    ("^Wodehouse, P", "Wodehouse, P. G. (Pelham Grenville)", "P.G. Wodehouse"),
    (r"^Wodehouse, P\. G\.", "Wodehouse, P. G. (Pelham Grenville)", "P.G. Wodehouse"),
    ("^Wodehouse, P. G. (Pelham Grenville)", "Wodehouse, P. G. (Pelham Grenville)", "P.G. Wodehouse"),
])
def test_literal_name_formats_match(selector, author, score_author):
    p = _plan(selector)
    text = _render(p, [_source(p, _book(1, "Valid", author)), _score(1, "B2", 55, score_author)])
    assert "Начните с **Valid**" in text
    assert author in text.split("\n\n")[0]


@pytest.mark.parametrize("selector,author", [
    ("^Doyle,", "Van Doyle, Arthur"),
    ("^Doyle, Arthur", "Doyle, Arthurson"),
    ("^Doyle, Arthur$", DOYLE),
    (SELECTOR, "Doyle, Arthur Conan Jr"),
    (SELECTOR, "Doyle, Arthur Conan (Junior)"),
])
def test_name_prefix_cannot_identify_other_people(selector, author):
    p = _plan(selector)
    text = _render(p, [_source(p, _book(1, "Wrong", author)), _score(1, "B2", 53, author)])
    assert "Рекомендую" not in text and "Wrong" not in text


def test_non_english_keeps_author_but_does_not_assume_english_readability():
    p = _plan(lang_hint="fr")
    text = _render(p, [_source(p, _book(1, "Livre")), _score(1, "B2", 57)])
    assert DOYLE in text and "не проверялся" in text and "Рекомендую" not in text


def test_wrong_edition_and_unrelated_score_stay_unrated():
    p = _plan()
    score = _score(1, "B2", 53)
    score.data["id"] = "PG3"
    text = _render(p, [_source(p, _book(1, "Book")), score, _score(2, "B2", 55)])
    assert "Нет оценки" in text and "Рекомендую" not in text


def test_wrong_author_and_wrong_score_cannot_displace_good_matches():
    p = _plan()
    source = _source(p, _book(1, "Wrong", "Wilde, Oscar"), _book(2, "OtherScore"),
                     _book(3, "Good"), _book(4, "Namesake", "Doyle, Richard"))
    text = _render(p, [source, _score(1, "B2", 59, "Wilde, Oscar"),
                      _score(2, "B2", 58, "Doyle, Richard"), _score(3, "B2", 55),
                      _score(4, "B2", 57, "Doyle, Richard")])
    assert "Рекомендую" in text and "**Good**" in text
    assert "Wrong" not in text and "Namesake" not in text and "Нет оценки" in text
    assert not any(x in text for x in ("Wilde", "Richard", "| 58 |", "| 59 |", "| 57 |"))


@pytest.mark.parametrize("case", ["author", "query", "wrong-pool", "duplicate", "ambiguous", "error"])
def test_unverifiable_scope_fails_closed_without_model_fallback(case):
    p = _plan("^Doyle," if case == "ambiguous" else SELECTOR)
    source = _source(p, _book(1, "Leak"))
    if case == "author":
        source.data["top"][0]["author"] = "Wilde, Oscar"
    elif case == "query":
        source.query["author_regex"] = "^Wilde,"
    elif case == "wrong-pool":
        source.data["author_regex"] = None
    elif case == "duplicate":
        source.data["top"].append(_book(1, "Other", "Wilde, Oscar"))
    elif case == "ambiguous":
        source.data["top"].append(_book(2, "Other", "Doyle, Richard"))
    elif case == "error":
        source = ToolResult.fail(source.tool, "internal", "secret")
    text = _render(p, [source, _score(1, "B2", 55)])
    assert "Doyle" in text and "Рекомендую" not in text
    assert all(term not in text for term in ("Leak", "secret", "Other"))


def test_empty_catalogue_no_score_and_only_harder_are_distinct():
    p = _plan()
    empty = _render(p, [_source(p)])
    assert "не найдено" in empty and DOYLE in empty
    pool = _source(p, _book(1, "Difficult"))
    unscored = _render(p, [pool, ToolResult.fail("book_readability", "timeout", "timeout")])
    assert "Оценить сложность" in unscored and "Нет оценки" in unscored
    hard = _render(p, [pool, _score(1, "C1", 43)])
    assert "нет точного совпадения" in hard and "Сложнее B2" in hard
    assert "Начните" not in hard and "Рекомендую" not in hard
