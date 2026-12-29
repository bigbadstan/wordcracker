"""Offline contemporary-English proxy. Never infer present-day use from PG dates."""
from __future__ import annotations

import math
import re

from scripts.v2._types import ToolResult
from scripts.v2.tool_registry import tool

_NAME = "word_usage_reference"
_SOURCE = "wordfreq 3.1.1 (English, through 2021)"
_CREDIT = ("Robyn Speer, wordfreq · Google Books Ngram Viewer · SUBTLEX, "
           "Marc Brysbaert & Boris New")
_URL = "https://github.com/rspeer/wordfreq"
_LICENSE = "https://creativecommons.org/licenses/by-sa/4.0/"


def _lookup(word: str) -> float:
    from wordfreq import zipf_frequency
    return zipf_frequency(word, "en", wordlist="best")


def _row(word: str, z: float) -> dict:
    if not math.isfinite(z) or not 0 <= z <= 9:
        raise ValueError("Invalid Zipf score")
    return dict(word=word, zipf=z or None, per_million=round(10 ** (z - 3), 4) if z else None,
                usage="common" if z >= 4 else "less_frequent" if z else "unknown",
                source=_SOURCE, credit=_CREDIT, source_url=_URL, license=_LICENSE)


@tool(name=_NAME, category="words",
      description="Offline English frequency estimates through 2021. No live data or trend.",
      input_schema={"type": "object", "properties": {
          "words": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 50},
      }, "required": ["words"]}, cost="cheap", cacheable=False)
def word_usage_reference(words: list[str]) -> ToolResult:
    query = {"words": words}
    if (not isinstance(words, list) or not 1 <= len(words) <= 50 or any(
            not isinstance(w, str) or len(w) > 100 or not re.fullmatch(
                r"[a-zA-Z]+(?:['’\-][a-zA-Z]+)*", w) for w in words)):
        return ToolResult.fail(_NAME, "invalid_args", "Expected 1–50 English words.", query=query)
    try:
        rows = [_row(w, _lookup(w.casefold())) for w in words]
    except (ImportError, OSError, ValueError, TypeError):
        return ToolResult.fail(_NAME, "internal", "English reference unavailable.", query=query)
    return ToolResult.success(_NAME, {
        "estimates": rows, "estimating_through": 2021, "common_threshold_per_million": 10,
        "common_threshold_zipf": 4, "word_count": len(words),
        "common_count": sum(r["usage"] == "common" for r in rows),
    }, query=query)


def render_usage(data: dict, words: list[str], ru: bool) -> str:
    from scripts.v2.template_executor import md_table

    rows = data["estimates"]
    if not words or [r["word"] for r in rows] != words or any(
            r != _row(r["word"], r["zipf"] or 0) for r in rows):
        raise ValueError("Incomplete or inconsistent frequency reference")
    common = [r["word"] for r in rows if r["usage"] == "common"]
    n = len(common)
    if (data["common_threshold_per_million"] != 10 or data["common_threshold_zipf"] != 4
            or data["estimating_through"] != 2021 or data["word_count"] != len(words)
            or data["common_count"] != n):
        raise ValueError("Invalid reference metadata")
    if ru:
        lead = (f"**Часто встречаются {n} из {len(words)}** — " + ", ".join(common) + "."
                if n else "**Нет слов с подтверждённой высокой частотой.**")
        caveat = ("Ориентир по английскому языку из wordfreq, данные до **2021 года**. "
                  "Частыми здесь считаю слова с оценкой от 10 вхождений на миллион (Zipf ≥ 4). "
                  "Это условный порог. Данных об употреблении именно сегодня нет. "
                  "Низкая частота сама по себе не означает, что слово устарело.")
        headers = ["Слово", "На миллион ≈", "Оценка"]
        labels = {"common": "Часто", "less_frequent": "Реже", "unknown": "Нет оценки"}
    else:
        lead = (f"**{n} of {len(words)} are common** — " + ", ".join(common) + "."
                if n else "**No words are confirmed above the frequency threshold.**")
        caveat = ("English estimates from wordfreq use data through **2021**. "
                  "Here ‘common’ means at least 10 occurrences per million (Zipf ≥ 4). "
                  "This is a heuristic. Current usage is unverified. Low frequency alone does not imply obsolescence.")
        headers = ["Word", "Per million ≈", "Estimate"]
        labels = {"common": "Common", "less_frequent": "Less frequent", "unknown": "Unknown"}
    table = md_table(headers, [[r["word"], f'{r["per_million"]:.3g}' if r["zipf"] else "—",
                               labels[r["usage"]]] for r in rows])
    return "\n\n".join([lead, caveat, table,
                        f"[{_CREDIT}]({_URL}) · [CC BY-SA 4.0]({_LICENSE})"])
