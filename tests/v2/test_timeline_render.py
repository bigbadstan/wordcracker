"""Deterministic history rendering including sparse intervals and many words."""
from copy import deepcopy

import pandas as pd
import pytest

from scripts import rag_tools
from scripts.v2 import rag_v2
from scripts.v2._types import ToolResult
from scripts.v2.timeline_render import render_timelines
from scripts.v2.tools.words.timeline import word_freq_timelines


def _batch(words, periods):
    series = []
    for i, word in enumerate(words):
        rows = []
        for j, (year, n, tokens) in enumerate(periods):
            hits = (16 if j == 0 else j) if i % 2 == 0 else 0
            rows.append(dict(bucket_start=year, bucket_end=year+24, period=f"{year}–{year+24}",
                             books=n, total_tokens=tokens, occurrences=hits,
                             per_million=round(1e6 * hits / tokens, 2)))
        series.append(dict(word=word, timeline=rows))
    used = sum(n for _, n, _ in periods)
    return dict(words=words, timelines=series, bucket_years=25, min_books_per_bucket=3,
                basis="auto", books_used=used, books_matched=used, books_reported=used,
                books_missing=0, books_with_proxy=used-1, books_with_pub_year=1,
                year_from=periods[0][0], year_to=periods[-1][0]+24, missing_periods=[])


@pytest.mark.parametrize("lang", ["ru", "en"])
def test_one_period_is_precise_and_does_not_claim_modern_usage(lang):
    data = _batch(["artistic", "never"], [(2000, 24, 1572573)])
    original = deepcopy(data)
    answer = render_timelines(data, lang)
    assert all(x in answer for x in ("2000–2024", "24", "1572573", "| artistic | 16 | 10.17 |",
                                     "| never | 0 | 0.0 |"))
    if lang == "ru":
        assert "| Слово | Вхождений | На миллион |" in answer
        assert "год рождения" in answer and "году издания" in answer and "нельзя судить" in answer
    else:
        assert "| Word | Occurrences | Per million |" in answer
        assert "birth year" in answer and "Publication year" in answer and "cannot establish" in answer
    assert original == data


def test_compact_comparison_keeps_every_word_and_uses_weighted_totals():
    words = [f"word{i}" for i in range(50)]
    periods = [(year, 4, 1000 + i) for i, year in enumerate(range(1500, 2025, 25))]
    text = render_timelines(_batch(words, periods), "en")
    assert "first, middle and last" in text
    assert "1500–1524" in text and "1750–1774" in text and "2000–2024" in text
    hits = 16 + sum(range(1, 21))
    rate = round(1e6 * hits / sum(tokens for _, _, tokens in periods), 2)
    assert f"| word0 | {hits} | {rate} |" in text
    rows = [line.split(" | ")[0][2:] for line in text.splitlines() if line.startswith("| word")]
    assert rows == words and len(text) < 6000


@pytest.mark.parametrize("lang", ["ru", "en"])
@pytest.mark.parametrize("n", [1, 21])
def test_corpus_date_method_and_all_rows_survive_numeric_review(lang, n):
    periods = [(1500 + 25*i, 100+i, 123456+i) for i in range(n)]
    data = _batch(["artistic", "word"], periods)
    result = ToolResult.success("word_freq_timelines", data, query={"words": data["words"]})
    text = render_timelines(data, lang)
    answer, _, audit, *_ = rag_v2._review_render(
        text, [result], "word_timeline", "", {"deterministic": True})
    assert not audit.has_issues() and answer == text


def test_actual_tool_clips_first_and_last_bins_and_marks_gaps(tmp_path, monkeypatch):
    years = [1804, 1805, 1806, 1812, 1834, 1836, 1837]
    frame = pd.DataFrame([dict(id=f"PG{i}", authoryearofbirth=None, pub_year=y, language="en")
                          for i, y in enumerate(years)])
    path = tmp_path / "counts.txt"
    path.write_text("sea\t1\nboat\t3\n", encoding="utf8")
    monkeypatch.setattr(rag_tools, "_metadata_df", lambda: frame)
    monkeypatch.setattr(rag_tools, "_counts_path", lambda pg: path)
    result = word_freq_timelines(["sea", "ice"], 10, "pub_year", 1803, 1838)
    text = render_timelines(result.data, "ru")
    assert "| Слово | 1803–1809 | 1830–1838 |" in text
    assert "1810–1829" in text and "неизвестна" in text
    assert "| sea | 3 / 250000.0 | 3 / 250000.0 |" in text
    assert "| ice | 0 / 0.0 | 0 / 0.0 |" in text
    assert "год рождения" not in text
    empty = word_freq_timelines(["sea", "ice"], 10, "pub_year", 1810, 1829)
    missing = render_timelines(empty.data, "en")
    assert "1810–1829" in missing and "unknown" in missing
    assert "| sea | — |" in missing and "| ice | — |" in missing and "0.0" not in missing


def test_positive_hit_below_display_resolution_and_escaped_label():
    data = _batch(["a|<b>"], [(1900, 40, 4_000_000_000)])
    answer = render_timelines(data, "en")
    assert r"| a\|&lt;b&gt; | 16 | <0.01 |" in answer


@pytest.mark.parametrize("fault", ["dates", "missing_row", "wrong_word", "wrong_rate", "wrong_books",
                                   "negative", "different_total", "scope", "unreported_gap"])
def test_invalid_or_missing_middle_data_cannot_be_hidden_by_preview(fault):
    data = _batch(["shore", "ice"], [(y, 4, 300) for y in range(1500, 2000, 25)])
    row = data["timelines"][1]["timeline"][7]
    if fault == "dates":
        row["bucket_start"] += 1
    if fault == "missing_row":
        data["timelines"][1]["timeline"].pop(7)
    if fault == "wrong_word":
        data["timelines"][0]["word"] = "another"
    if fault == "wrong_rate":
        row["per_million"] = 1
    if fault == "wrong_books":
        data["books_used"] -= 1
    if fault == "negative":
        row["occurrences"] = -1
    if fault == "different_total":
        row["total_tokens"] += 1
    if fault == "scope":
        data["year_from"] += 1
    if fault == "unreported_gap":
        for entry in data["timelines"]:
            entry["timeline"].pop(7)
        for key in ("books_used", "books_reported", "books_with_proxy", "books_matched"):
            data[key] -= 4
    answer = render_timelines(data, "ru")
    assert "Не удалось" in answer and "|" not in answer
