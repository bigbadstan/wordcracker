"""One-step temporal evidence, with no model or corpus dependency."""
from unittest.mock import patch

import pytest

from scripts.v2 import cache, rag_v2
from scripts.v2.evidence_render import render_evidence
from scripts.v2.planner import entities, intent, plan
from scripts.v2.tools.authors.top_ngrams import top_ngrams_by_author
from scripts.v2.tools.words.timeline import word_freq_timeline


def _plan(q):
    return plan.build(intent.classify(q).label, entities.extract(q))


def _checked(p, r):
    text = render_evidence(p, [r])
    assert text
    cached = cache._from_payload(r.to_dict(), tool=r.tool, stale=False)
    assert render_evidence(p, [cached]) == text
    final, _, audit, *_ = rag_v2._review_render(text, [r], p.intent, "", {"deterministic": True})
    assert not audit.mismatches
    assert final == text
    return text


def _series(years, basis="auto"):
    return dict(word="blood", basis=basis, bucket_years=10,
                timeline=[dict(period=f"{y}-{y+9}", books=7, total_tokens=250000,
                               occurrences=i) for i, y in enumerate(years)])


def _timeline(years):
    p = _plan("Как менялась частота слова blood по десятилетиям?")
    with patch("scripts.rag_tools.word_freq_timeline", return_value=_series(years)):
        return p, word_freq_timeline(**p.steps[0].args)


def test_keep_all_decades_and_distinguish_missing_from_zero():
    p, r = _timeline([y for y in range(1500, 2030, 10) if y != 1570])
    text = _checked(p, r)
    assert text.count("\n| ") == 54
    assert "| 1500–1509 | 7 | 250000 | 0 | 0.0 |" in text
    assert "| 2020–2029 | 7 | 250000 | 51 | 204.0 |" in text
    assert "1570–1579" in text and "| 1570" not in text
    assert "на миллион" in text and "год рождения" in text and "год издания" in text


def test_sparse_and_fallback_date_basis_are_explicit():
    p, r = _timeline([1850, 1860])
    assert "Мало периодов" in _checked(p, r)
    p.steps[0].args["basis"] = "pub_year"
    with patch("scripts.rag_tools.word_freq_timeline",
               side_effect=[_series([2000], "pub_year"), _series([1850, 1860, 1870])]):
        result = word_freq_timeline(**p.steps[0].args)
    text = _checked(p, result)
    assert "Недостаточно данных" in text and "год рождения" in text and "2000" not in text
    with patch("scripts.rag_tools.word_freq_timeline", return_value=_series([1850, 1860, 1870], "pub_year")):
        result = word_freq_timeline(**p.steps[0].args)
    assert "год рождения" not in _checked(p, result)


@pytest.mark.parametrize("field,value", [("books", 1), ("total_tokens", 0),
                                         ("per_million", 99), ("bucket_end", 1930)])
def test_invalid_period_does_not_become_a_partial_series(field, value):
    p, r = _timeline([1900, 1910, 1920])
    r.data["timeline"][1][field] = value
    text = render_evidence(p, [r])
    assert text and "не удалось" in text.lower() and "|" not in text


def test_period_scope_counts_and_sampling():
    p = _plan("Какие слова характерны для XIX века?")
    raw = dict(author_regex=".*", n=1, top=[{"ngram": "hello", "count": 123}],
               books_matched=30224, books_used=5990, books_capped=True,
               max_books=6000, total_ngrams=256253740)
    with patch("scripts.rag_tools.top_ngrams_by_author", return_value=raw):
        r = top_ngrams_by_author(**p.steps[0].args)
    text = _checked(p, r)
    assert all(v in text for v in ("1800–1899", "год рождения", "30224", "5990", "6000",
                                  "скачивани", "характерност", "| hello | 123 |"))
    r.query["year_from"] = 1850
    assert "hello" not in (render_evidence(p, [r]) or "")
