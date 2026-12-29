"""Validated historical word comparisons independent of the model renderer."""
from __future__ import annotations

from html import escape

from scripts.v2.template_executor import md_table


def _label(word: str) -> str:
    if not isinstance(word, str) or len(word.split()) != 1:
        raise ValueError("invalid timeline word")
    text = escape(word.strip(), quote=False)
    for ch in "\\*_`[]":
        text = text.replace(ch, "\\" + ch)
    return text


def _period(start: int, end: int) -> str:
    return str(start) if start == end else f"{start}–{end}"


def _check(data: dict) -> None:
    """Check the entire matrix before selecting a compact set of columns."""
    words, series = data["words"], data["timelines"]
    if not isinstance(words, list) or not words or [s["word"] for s in series] != words:
        raise ValueError("word order")
    width = data["bucket_years"]
    threshold = data.get("min_books_per_bucket", 3)
    lower, upper = data.get("year_from"), data.get("year_to")
    if (type(width) is not int or not 1 <= width <= 100
            or type(threshold) is not int or threshold < 3
            or any(v is not None and type(v) is not int for v in (lower, upper))
            or lower is not None and upper is not None and lower > upper):
        raise ValueError("date scope")
    used, matched = data["books_used"], data["books_matched"]
    pub, proxy = data["books_with_pub_year"], data["books_with_proxy"]
    if (data["basis"] not in ("auto", "pub_year", "birth_plus_30")
            or any(type(v) is not int or v < 0 for v in (used, matched, pub, proxy))
            or used > matched or used != pub + proxy
            or data.get("books_missing", matched - used) != matched - used
            or data["basis"] == "pub_year" and proxy
            or data["basis"] == "birth_plus_30" and pub):
        raise ValueError("date basis or book coverage")

    def bounds(row):
        start, end, books = row["bucket_start"], row["bucket_end"], row["books"]
        if any(type(v) is not int for v in (start, end, books)):
            raise ValueError("invalid interval")
        base = start // width * width
        left = max(base, lower, 1500) if lower is not None else base
        right = base + width - 1
        if upper is not None:
            right = min(upper, right, 2030)
        if (start != left or end != right or start > end or start > 2030 or end < 1500
                or row.get("period", f"{start}–{end}") != f"{start}–{end}"):
            raise ValueError("period outside scope")
        return start, end, books

    expected = None
    for entry in series:
        bins = []
        for row in entry["timeline"]:
            start, end, books = bounds(row)
            total, hits, rate = row["total_tokens"], row["occurrences"], row["per_million"]
            if (books < threshold or type(total) is not int or total < books
                    or type(hits) is not int or not 0 <= hits <= total
                    or type(rate) not in (float, int) or rate != round(1_000_000 * hits / total, 2)
                    or row.get("freq_per_million", rate) != rate or row.get("count", hits) != hits
                    or bins and start <= bins[-1][1]):
                raise ValueError("invalid counts or overlapping periods")
            bins.append((start, end, books, total))
        if expected is not None and bins != expected:
            raise ValueError("different denominators")
        expected = bins
    gaps = [bounds(row) for row in data["missing_periods"]]
    shown = sum(b[2] for b in expected)
    visible_tokens = sum(b[3] for b in expected)
    if (any(not 0 <= b[2] < threshold for b in gaps)
            or shown + sum(g[2] for g in gaps) != used
            or data.get("total_tokens", visible_tokens) < visible_tokens
            or data.get("books_reported", shown) != shown):
        raise ValueError("inconsistent period coverage")
    spans = sorted([(b[0], b[1]) for b in expected + gaps])
    if any(right[0] != left[1] + 1 for left, right in zip(spans, spans[1:])):
        raise ValueError("unreported or overlapping gaps")
    if spans and ((lower is not None and spans[0][0] != max(lower, 1500))
                  or (upper is not None and spans[-1][1] != min(upper, 2030))):
        raise ValueError("truncated interval")


def _rate(hits: int, total: int) -> str:
    value = round(1_000_000 * hits / total, 2)
    return "<0.01" if hits and not value else str(value)


def _render(data: dict, ru: bool) -> str:
    _check(data)
    series = data["timelines"]
    bins = series[0]["timeline"]
    parts = ["### Частота слов в англоязычных книгах" if ru else "### Word frequencies in English books"]
    used, matched = data["books_used"], data["books_matched"]
    pub, proxy = data["books_with_pub_year"], data["books_with_proxy"]
    parts.append(f"Книг с данными о частотах — {used} из {matched}. Датировка по году издания — {pub}." if ru else
                 f"Word counts available for {used} of {matched} books. Publication year used for {pub}.")
    if proxy:
        parts.append(f"Книг с приближённой датой — {proxy}. Ориентир — год рождения автора плюс тридцать лет." if ru else
                     f"Estimated dates for {proxy} books use the author’s birth year plus thirty years.")
    parts.append("По историческому корпусу нельзя судить о современной разговорной речи." if ru else
                 "This historical corpus cannot establish current usage in everyday speech.")

    gaps = []
    for g in sorted(data["missing_periods"], key=lambda r: r["bucket_start"]):
        start, end = g["bucket_start"], g["bucket_end"]
        if gaps and start == gaps[-1][1] + 1:
            start, _ = gaps.pop()
        gaps.append((start, end))
    if gaps:
        labels = ", ".join(_period(start, end) for start, end in gaps)
        threshold = data.get("min_books_per_bucket", 3)
        parts.append(f"Недостаточно данных за {labels}. Минимальное число книг на интервал — {threshold}. "
                     "Частота за эти периоды неизвестна." if ru else
                     f"Insufficient data for {labels}. Each interval needs at least {threshold} books. "
                     "Frequencies for these periods are unknown.")
    if ((data.get("year_from") is not None and data["year_from"] < 1500)
            or (data.get("year_to") is not None and data["year_to"] > 2030)):
        parts.append("Охват ограничен 1500–2030 годами." if ru else "Coverage is limited to 1500–2030.")

    word = "Слово" if ru else "Word"
    if not bins:
        parts.append("Нет периодов с достаточными данными." if ru else "No periods have enough data.")
        parts.append(md_table([word, "Частота" if ru else "Frequency"],
                              [[_label(s["word"]), "—"] for s in series]))
        return "\n\n".join(parts)

    n = len(bins)
    indices = [0, n // 2, n - 1] if n > 4 else list(range(n))
    labels = [_period(bins[i]["bucket_start"], bins[i]["bucket_end"]) for i in indices]
    if n > 4:
        parts.append("Показаны частоты за первый, средний и последний периоды. Итоги охватывают все периоды "
                     "с достаточными данными. Частота рассчитана на миллион токенов." if ru else
                     "The first, middle and last periods show rates per million tokens. Totals and overall rates "
                     "cover all periods with enough data.")
    elif n > 1:
        parts.append("В каждой ячейке указаны число вхождений и частота на миллион токенов." if ru else
                     "Each cell shows occurrences and the rate per million tokens.")
    else:
        parts.append("Частота рассчитана на миллион токенов." if ru else "Rates are per million tokens.")
    for label, i in zip(labels, indices):
        b = bins[i]
        parts.append(f"{label} · книг — {b['books']}, токенов — {b['total_tokens']}." if ru else
                     f"{label} · {b['books']} books, {b['total_tokens']} tokens.")

    columns = [word]
    if n == 1 or n > 4:
        columns.extend(["Вхождений", "На миллион"] if ru else ["Occurrences", "Per million"])
    if n > 1:
        columns.extend(labels)
    rows = []
    for s in series:
        timeline = s["timeline"]
        cells = [_label(s["word"])]
        if n == 1 or n > 4:
            hits = sum(r["occurrences"] for r in timeline)
            total = sum(r["total_tokens"] for r in timeline)
            cells.extend([str(hits), _rate(hits, total)])
        if n > 1:
            for i in indices:
                hits = timeline[i]["occurrences"]
                rate = _rate(hits, timeline[i]["total_tokens"])
                cells.append(rate if n > 4 else f"{hits} / {rate}")
        rows.append(cells)
    parts.append(md_table(columns, rows))
    return "\n\n".join(parts)


def render_timelines(data: dict, lang: str) -> str:
    """Render every requested word, or decline an inconsistent series as a whole."""
    ru = lang.lower().startswith("ru")
    try:
        return _render(data, ru)
    except (AttributeError, IndexError, KeyError, TypeError, ValueError, OverflowError):
        return "Не удалось подтвердить данные за период." if ru else "Could not verify the period data."
