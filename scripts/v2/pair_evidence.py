"""Compare sampled English editions for two authors, independently of book-vs-book plans."""
from __future__ import annotations

import re
from statistics import median

from scripts.v2.reader_evidence import _BANDS
from scripts.v2.template_executor import md_table, safe_str
from scripts.v2.view_types import DataValidity

_POOL = "top_books_by_downloads"


def _pool(step, source, name):
    from scripts.v2.planner.research import _literal_selector

    if not source.ok:
        return {}
    args, data = step.args, source.data
    selector = args.get("author_regex")
    if (step.tool != _POOL or source.tool != _POOL or source.warnings
            or source.data_validity in (DataValidity.BROKEN, DataValidity.PARTIAL)
            or args.get("lang") != "en" or args.get("top") != 3 or args.get("for_reading") is not True
            or selector != _literal_selector(name) + "$"
            or any(source.query.get(k) != args[k] for k in ("top", "lang", "author_regex", "for_reading"))
            or data.get("lang") != "en" or data.get("author_regex") != selector
            or not isinstance(data.get("top"), list) or len(data["top"]) > 3):
        raise ValueError("Wrong reading pool")
    # A conflicting row cannot be attributed to the requested author.
    books = {}
    for row in data["top"]:
        if row.get("author") != name:
            continue
        pg, title = row["id"], row["title"]
        if (not re.fullmatch(r"PG[1-9][0-9]{0,8}", pg) or pg in books
                or not isinstance(title, str) or not safe_str(title, default="")):
            raise ValueError("Unverified edition")
        books[pg] = " ".join(title.split())
    return books


def _rank(score, target):
    if not score:
        return (4,)
    ease, level = score
    if not target or target == level:
        return 0, -ease
    if level == "B1-B2" and target in ("B1", "B2"):
        return 1, -ease
    gap = _BANDS.index(level) - _BANDS.index(target)
    return (2 if gap < 0 else 3), abs(gap), -ease


def pair_table(plan, results) -> dict | None:
    """Score all editions by verified PG id, then limit examples per author.

    The per-author statistics belong to the same rows in the notebook,
    spreadsheet and chat, even when only one example per author is shown.
    """
    from scripts.v2.evidence_render import _name_key, _scores

    try:
        e = plan.entities
        names = e.raw_misc.get("author_pair")
        if (plan.intent != "book_readability_compare" or not isinstance(names, list) or len(names) != 2
                or not all(map(_name_key, names)) or _name_key(names[0]) == _name_key(names[1])
                or e.cefr and e.cefr not in _BANDS
                or e.top_n is not None and (type(e.top_n) is not int or not 1 <= e.top_n <= 3)
                or not results or len(plan.steps) < 2 or any(r.tool != _POOL for r in results[:2])
                or any(r.tool != "book_readability" for r in results[2:])
                or any(r.source_info and r.source_info.has_user_uploads for r in results)):
            return None
        rows, seen = [], set()
        for name, step, source in zip(names, plan.steps, results):
            books = _pool(step, source, name)
            if seen.intersection(books):
                return None
            seen.update(books)
            scores = _scores(results[2:], set(books), _name_key(name))
            # The catalogue truncates long titles at 120 characters.
            for r in results[2:]:
                pg = r.query.get("pg_id")
                if pg not in scores:
                    continue
                title = r.data.get("title", books[pg])
                if (r.data_validity not in (None, DataValidity.OK) or not isinstance(title, str)
                        or " ".join(title[:120].split()) != books[pg]):
                    scores.pop(pg)
            middle = round(median(s[0] for s in scores.values()), 2) if scores else None
            ordered = sorted(books, key=lambda pg: _rank(scores.get(pg), e.cefr))
            for pg in ordered[:e.top_n or 2]:
                ease, level = scores.get(pg, (None, None))
                rows.append([pg, books[pg], name, level, ease, middle, len(scores)])
        if rows:
            return {"tool": "author_readability",
                    "columns": ["pg_id", "title", "author", "cefr", "flesch", "median_flesch", "rated"],
                    "rows": rows, "col_meta": {"title": {"kind": "book", "id_col": "pg_id"}}}
    except (AttributeError, IndexError, KeyError, TypeError, ValueError, OverflowError):
        return None
    return None


def _examples(first, target, ru):
    """Distinguish the easiest starting point from the median of a whole pool."""
    from scripts.v2.evidence_render import _label

    if target:
        groups = [_rank((r[4], r[3]), target)[0] for r in first]
        if min(groups) == 3:
            rule = (f"Все оценённые книги сложнее {target}. Сначала показаны ближайшие к этому уровню." if ru else
                    f"All rated books are above {target}. The closest options come first.")
        elif 0 not in groups:
            rule = (f"Точных совпадений с {target} нет. В приоритете пограничные и более лёгкие варианты."
                    if ru else f"No exact match for {target}. Borderline and easier options take priority.")
        else:
            rule = (f"В первую очередь показаны книги уровня {target}." if ru else
                    f"Books rated {target} are shown first for each author where available.")
    else:
        rule = ("Для примера у каждого автора сначала взята самая лёгкая из оценённых книг." if ru else
                "The examples start with each author’s easiest rated book.")
    if len(first) != 2:
        return rule
    easy, other = sorted(first, key=lambda r: _BANDS.index(r[3]))
    a, b = easy[3], other[3]
    if a == b:
        return rule + (f" У первых примеров одинаковый уровень {a}." if ru else
                       f" Both first examples are rated {a}.")
    if "B1-B2" in (a, b) and {a, b} & {"B1", "B2"}:
        return rule + (f" Уровни первых примеров пересекаются ({a} и {b})." if ru else
                       f" The first examples have overlapping levels ({a} and {b}).")
    title = _label(easy[1])
    return rule + (f" Если сравнить первые книги у обоих авторов, проще **{title}** ({a} против {b})." if ru else
                   f" Comparing each author’s first example, **{title}** is easier ({a} vs {b}).")


def render_pair(plan, results, ru: bool) -> str:
    from scripts.v2.evidence_render import _label

    table = pair_table(plan, results)
    if not table:
        return ("Нет проверенных данных об изданиях. Сравнить сложность чтения не удалось." if ru else
                "No editions could be verified for this readability comparison.")
    rows = table["rows"]
    first = {}
    for row in rows:
        if row[5] is not None:
            first.setdefault(row[2], row)
    missing = [_label(n) for n in plan.entities.raw_misc["author_pair"] if n not in first]
    if missing:
        authors = " / ".join(missing)
        lead = (f"Сравнить сложность пока нельзя. Нет надёжных оценок для **{authors}**." if ru else
                f"A comparison is unavailable. No reliable scores for **{authors}**.")
    else:
        best, other = sorted(first.values(), key=lambda r: -r[5])
        if best[5] == other[5]:
            lead = ("По медиане Flesch эти две выборки одинаково сложны." if ru else
                    "Both samples have the same median Flesch score.")
        else:
            author, second = _label(best[2]), _label(other[2])
            lead = (f"В этой выборке легче читать фрагменты книг **{author}**. "
                    f"Медиана Flesch — {best[5]} против {other[5]} у **{second}**." if ru else
                    f"In this sample the excerpts by **{author}** are easier to read. "
                    f"The median Flesch score is {best[5]} vs {other[5]} for **{second}**.")
    headers = (["PG", "Название", "Автор", "CEFR", "Flesch", "Медиана Flesch", "Замеров"] if ru else
               ["PG", "Title", "Author", "CEFR", "Flesch", "Median Flesch", "Rated"])
    parts = [lead]
    if first:
        parts.append(_examples(list(first.values()), plan.entities.cefr, ru))
    parts.append(md_table(headers, [[pg, _label(title), _label(name), *values]
                                   for pg, title, name, *values in rows]))
    if any(row[3] is None for row in rows):
        parts.append("Прочерк означает, что оценку получить не удалось." if ru else
                     "A dash indicates an unavailable score.")
    if not first:
        return "\n\n".join(parts)
    parts.append("Чем выше Flesch, тем легче читать. CEFR оценён приблизительно по началу текста. "
                 "Медиана учитывает все замеры по автору, даже если в таблице показана лишь часть книг."
                 if ru else "Higher Flesch means easier reading. CEFR is estimated from each opening excerpt. "
                 "Each median includes all rated books for that author, even those omitted from the table.")
    parts.append("Выборка по числу скачиваний мала и может смешивать сборники, поэзию, периодику и прозу. "
                 "Вывод относится только к этим фрагментам. Судить по ним о стиле автора в целом нельзя."
                 if ru else "This small sample by download rank can mix collections, poetry, periodicals and prose. "
                 "These excerpts alone cannot establish the difficulty of an author’s style overall.")
    return "\n\n".join(parts)
