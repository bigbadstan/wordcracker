"""Private, deterministic ranking of a small, verified pool of English editions."""
from __future__ import annotations

import re
from copy import deepcopy
from unicodedata import normalize

from scripts.v2.lexeme import WORD
from scripts.v2.template_executor import md_table


def _form(word: str) -> str:
    return normalize("NFC", word).casefold().replace("’", "'")


def _sample_hits(result, focus, known):
    """Check the same leading text that book_readability scored. No cache writes."""
    from scripts.rag_tools import _GUTENBERG_HEADER, _GUTENBERG_FOOTER
    from scripts.v2.tools.books.top_books import _TEXTS

    pg = result.query["pg_id"]
    size = result.data.get("sampled_chars")
    limit = result.query.get("sample_chars", 200_000)
    if (not re.fullmatch(r"PG[1-9][0-9]{0,8}", pg) or type(size) is not int
            or type(limit) is not int or not 0 < size <= limit <= 200_000):
        return None
    # Bound the extra work even with a malformed or extremely long header.
    try:
        with (_TEXTS / (pg.lower() + ".txt")).open(encoding="utf-8", errors="replace") as fh:
            text = fh.read(limit + 65_536)
    except TimeoutError:
        raise
    except OSError:
        return None
    if header := _GUTENBERG_HEADER.search(text):
        text = text[header.end():]
    if footer := _GUTENBERG_FOOTER.search(text):
        text = text[:footer.start()]
    text = text[:limit]
    if len(text) != size:
        return None
    # On a stale score, never combine two different samples into one claim.
    if "words" in result.data and result.data["words"] != len(re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", text)):
        return None
    words = set(WORD.findall(_form(text)))
    return len(words & focus), len(words & known)


_BANDS = ("A1", "A2", "B1", "B1-B2", "B2", "C1", "C2", "C2+")
_FIT = ("exact", "borderline", "easier", "harder", "excluded", "unrated")


def reader_table(plan, results) -> dict | None:
    """Use the same source, edition and score checks as the visible answer."""
    from scripts.v2.evidence_render import _ranked_books

    if (plan.intent != "learning_books" or not results
            or not isinstance((plan.entities.raw_misc or {}).get("reader"), dict)):
        return None
    try:
        if any(r.source_info and r.source_info.has_user_uploads for r in results):
            return None
        table = _ranked_books(plan, results, ru=False, table_only=True)
        return deepcopy(table) if isinstance(table, dict) else None
    except (AttributeError, KeyError, TypeError, ValueError, OverflowError):
        return None


def rank_editions(e, pool, results, scores) -> dict:
    """Prefer the requested band, then nearby easier options. Compare word
    coverage only within a band. Missing text is distinct from zero matches.
    """
    reader = e.raw_misc["reader"]
    focus = {_form(w) for w in reader["focus"]}
    known = {_form(w) for w in reader["known"]}
    target = e.cefr
    index = _BANDS.index(target)
    # Reuse only this turn's computed rows for Markdown and structured output.
    # Never mutate a tool result, which might be held in the shared cache.
    samples = [(r.query.get("pg_id"), r.query.get("sample_chars"),
                r.data.get("sampled_chars"), r.data.get("words"))
               for r in results if r.query.get("pg_id") in scores]
    key = hash(repr((reader, target, e.exclude_archaic, e.top_n, pool, scores, samples)))
    cached = e.raw_misc.get("_reader_table")
    if cached and cached[0] == key:
        return cached[1]
    matches = {}
    if focus or known:
        for r in results:
            pg = r.query.get("pg_id")
            if pg in scores:
                matches[pg] = _sample_hits(r, focus, known)

    def rank(pg):
        if pg not in scores:
            return (5,)
        ease, band = scores[pg]
        gap = _BANDS.index(band) - index
        if e.exclude_archaic and band == "C2+":
            return (4,)
        if band == "B1-B2" and target in ("B1", "B2"):
            group = 1
        else:
            group = 0 if not gap else 2 if gap < 0 else 3
        study, familiar = matches.get(pg) or (-1, -1)
        return group, abs(gap), -study, -familiar, -ease

    by_id = {row["id"]: row for row in pool}
    rows = []
    for pg in sorted(by_id, key=rank)[:e.top_n or len(by_id)]:
        item = by_id[pg]
        ease, band = scores.get(pg, (None, None))
        study, familiar = matches.get(pg) or (None, None)
        rows.append([pg, item.get("title") or pg, item.get("author"), band, ease,
                     study if focus else None, familiar if known else None, _FIT[rank(pg)[0]]])
    table = {"tool": "reader_books",
             "columns": ["pg_id", "title", "author", "cefr", "flesch", "focus_hits", "known_hits", "fit"],
             "rows": rows, "col_meta": {"title": {"kind": "book", "id_col": "pg_id"}}}
    e.raw_misc["_reader_table"] = (key, table)
    return table


def reader_sections(e, books, table, ru: bool) -> list[str]:
    reader = e.raw_misc["reader"]
    focus = {_form(w) for w in reader["focus"]}
    known = {_form(w) for w in reader["known"]}
    target = e.cefr
    best, _, _, band, _, study, familiar, fit = table["rows"][0]
    group = _FIT.index(fit)
    parts = []
    if group == 5:
        parts.append("Нет надёжных оценок сложности. Выбрать книгу по уровню не удалось." if ru else
                     "No reliable scores are available to recommend a book for this level.")
    elif group >= 3:
        parts.append("Все оценённые книги сложнее целевого уровня или исключены фильтром." if ru else
                     "All rated books are above your target level or excluded by the filter.")
    else:
        title = books[best][0]
        if group == 0:
            parts.append(f"Начните с **{title}**. Оценка фрагмента совпадает с вашим уровнем {target}." if ru else
                         f"Start with **{title}**. The sample matches your target level of {target}.")
        elif group == 1:
            parts.append(f"Точного совпадения с {target} нет. **{title}** — пограничный вариант ({band})." if ru else
                         f"No exact match for {target}. **{title}** is a borderline option ({band}).")
        else:
            parts.append(f"Точного совпадения с {target} нет. Для более лёгкого чтения попробуйте **{title}** ({band})."
                         if ru else f"No exact match for {target}. For an easier read, try **{title}** ({band}).")
        if study is not None or familiar is not None:
            details = []
            if focus:
                details.append(f"{study} из {len(focus)} изучаемых слов" if ru else
                               f"{study} of {len(focus)} focus words")
            if known:
                details.append(f"{familiar} из {len(known)} знакомых слов" if ru else
                               f"{familiar} of {len(known)} known words")
            parts.append(("Совпадения во фрагменте — " if ru else "Matches in the sample — ") +
                         (" и " if ru else " and ").join(details) + ".")

    labels = (["Точное совпадение", "Пограничный", "Легче", "Сложнее", "Исключено", "Нет оценки"] if ru else
              ["Exact match", "Borderline", "Easier", "Harder", "Excluded", "Unrated"])
    headers = ["PG", "Название", "Автор"] if ru else ["PG", "Title", "Author"]
    headers.extend(["CEFR", "Flesch"])
    if focus:
        headers.append("Изучаемые" if ru else "Focus")
    if known:
        headers.append("Знакомые" if ru else "Known")
    headers.append("По уровню" if ru else "Level fit")
    rows = []
    incomplete = False
    for pg, _, _, band, ease, study, familiar, fit in table["rows"]:
        row = [pg, *books[pg][:2], band or "—", str(ease) if ease is not None else "—"]
        for hits, terms in ((study, focus), (familiar, known)):
            if terms:
                incomplete |= hits is None
                row.append(f"{hits} / {len(terms)}" if hits is not None else "—")
        rows.append([*row, labels[_FIT.index(fit)]])
    parts.append(md_table(headers, rows))
    if focus or known:
        if focus and known:
            order = ("При равном уровне сначала учитываю число изучаемых слов, затем знакомых." if ru else
                     "Within a level, focus words take priority over known words.")
        else:
            order = ("При равном уровне выше книги с большим числом совпадений." if ru else
                     "Within a level, more matches rank higher.")
        parts.append(order + (" Считаю разные словоформы во фрагменте без учёта регистра. "
                              "Это не проверка знания слов." if ru else
                              " Counts use distinct exact forms in the sample, ignoring case. "
                              "This does not measure vocabulary knowledge."))
        if incomplete:
            parts.append("Прочерк означает, что совпадения проверить не удалось." if ru else
                         "A dash means the sample could not be checked.")
    else:
        parts.append("Списки слов пусты. Внутри уровня выше книги с более высоким Flesch." if ru else
                     "No word lists supplied. Within a level, higher Flesch scores rank first.")
    parts.append("CEFR — примерная оценка по началу текста. Чем выше Flesch, тем легче чтение. "
                 "Прочитанные издания исключены по номеру PG. Другие издания того же произведения могут остаться."
                 if ru else "CEFR is estimated from the start of each text. Higher Flesch means easier reading. "
                 "Read editions are excluded by PG number. Other editions of the same work may remain.")
    if e.exclude_archaic:
        parts.append("Фильтр исключает C2+. Архаизмы по отдельным словам не проверялись." if ru else
                     "The filter excludes C2+. Individual archaisms were not checked.")
    return parts
