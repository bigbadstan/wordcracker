"""Direct Markdown for keyness, download rankings and reading-level plans.

Use the filtered ToolResult rows, not the compact LLM payload or the
preview view (which omits counts and may cap each side of a comparison).
Unsupported plans return None so normal rendering can handle their notes.
"""
from __future__ import annotations

from html import escape
from math import isfinite
import re
from typing import TYPE_CHECKING

from scripts.v2._types import ToolResult
from scripts.v2.template_executor import md_table, safe_str
from scripts.v2.view_types import DataValidity

if TYPE_CHECKING:
    from scripts.v2.planner.plan import QueryPlan


def _label(value: str) -> str:
    if not isinstance(value, str) or not safe_str(value, default=""):
        raise ValueError("missing label")
    text = escape(" ".join(value.split()), quote=False)
    for ch in "\\*_`[]":
        text = text.replace(ch, "\\" + ch)
    return text


def _author(regex: str) -> str:
    if regex.startswith("^") and (regex.endswith("$") or "\\" in regex):
        from scripts.v2.planner.research import _literal_selector, _rank_name, _selector_text
        literal = _selector_text(regex)
        if _rank_name(literal) and _literal_selector(literal) == regex.removesuffix("$"):
            return _label(literal)
    name = regex.removeprefix("^").removesuffix("$").rstrip(",")
    if any(c in name for c in "()[]{}+?*|^$"):
        raise ValueError("complex author selector")
    return _label(name)


def _number(v: float | int) -> str:
    if type(v) not in (float, int) or not isfinite(v):
        raise ValueError("invalid statistic")
    return str(v)


def _table(rows: list[dict], ru: bool, *, book: bool = False) -> str:
    if not isinstance(rows, list):
        raise ValueError("missing list")
    if not rows:
        return ("При этих условиях характерных слов не найдено." if ru else
                "No signature words matched these filters.")
    scope = ("В книге" if ru else "In book") if book else ("У автора" if ru else "By author")
    keys = ("book_count" if book else "author_count", "corpus_count", "g2", "log_ratio", "rel_freq")
    # Keep the word in column one for translation and export follow-ups.
    return md_table(
        ["Слово" if ru else "Word", scope, "В корпусе" if ru else "In corpus",
         "G²", "LogRatio", "rel_freq (×)"],
        [[_label(r["word"]), *(_number(r[k]) for k in keys)] for r in rows],
    )


def _threshold(data: dict, ru: bool, *, compare: bool = False) -> str:
    key = "min_corpus_count" if compare else "effective_min_corpus_count"
    used = _number(data[key])
    note = ("Минимум вхождений во всём корпусе" if ru else "Minimum corpus count") + f" — {used}"
    if data.get("_threshold_auto_lowered"):
        original = _number(data["min_corpus_count_requested"])
        note += (f" (порог снижен с {original})" if ru else f" (lowered from {original})")
    return note


def _single(result: ToolResult, ru: bool) -> list[str]:
    d = result.data
    book = result.tool == "affinity_by_book"
    if book:
        if not d["pg_id"].startswith("PG") or d["pg_id"] != result.query["pg_id"]:
            raise ValueError("unconfirmed edition")
        name = _label(d["title"])
        if d.get("author"):
            name += " · " + _label(d["author"])
    else:
        if d["author_regex"] != result.query["author_regex"]:
            raise ValueError("unconfirmed author")
        name = _author(d["author_regex"])
    # Disk cache serializes ToolResult.to_dict(drop_empty=True), which
    # omits a null pos_filter and omits top when top_returned is zero.
    rows = d.get("top", [])
    if d["top_returned"] != len(rows) or d["top_returned"] > d["top_requested"]:
        raise ValueError("row count mismatch")
    n, requested = _number(d["top_returned"]), _number(d["top_requested"])
    count = f"В выдаче {n} из {requested}" if ru else f"Returned {n} of {requested}"
    pos = d.get("pos_filter")
    if pos != result.query.get("pos_filter"):
        raise ValueError("unconfirmed part of speech")
    if pos:
        name += " · " + ", ".join(_label(p) for p in pos)
    sort = {"keyness": "G²", "logratio": "LogRatio", "freq": "rel_freq"}[d["sort_by"]]
    filters = [_threshold(d, ru), f"G² ≥ {_number(d['min_ll'])}"]
    if not book:
        filters.append(("минимум у автора " if ru else "minimum author count ") +
                       _number(result.query["min_author_count"]))
    if d["exclude_stopwords"]:
        filters.append("без стоп-слов" if ru else "stop words excluded")
    filters.append(("сортировка по " if ru else "ranked by ") + sort)
    sections = ["### " + name, count + ". " + " · ".join(filters) + ".",
                _table(rows, ru, book=book)]
    if not book and d.get("clean") is not True and rows:
        sections.append("В списке могли остаться имена собственные." if ru else
                        "The list may still contain proper names.")
    return sections


def _compare(results: list[ToolResult], ru: bool) -> list[str]:
    result = results[-1]
    d = result.data
    selectors = [result.query["author1_regex"], result.query["author2_regex"]]
    if [d["author1"]["regex"], d["author2"]["regex"]] != selectors:
        raise ValueError("mismatched authors")
    names = [_author(rx) for rx in selectors]
    if names[0] == names[1]:
        raise ValueError("identical author selectors")
    if len(results) == 3:
        for i, probe in enumerate(results[:2]):
            if probe.query["author_regex"] != selectors[i]:
                raise ValueError("mismatched metadata")
            matched = probe.data["authors_matched"]
            if not isinstance(matched, list) or len(matched) != 1:
                raise ValueError("ambiguous author")
            names[i] = _label(matched[0])
    # These are ranked lists, not disjoint sets. v1 computes overlap on
    # a larger candidate pool, so shared rows can fall outside either list.
    sides = [d.get("top_unique_a", []), d.get("top_unique_b", [])]
    if any(min(len(rows), 30) != side["signature_words_count"]
           for rows, side in zip(sides, d["entities"], strict=True)):
        raise ValueError("signature count mismatch")
    sections = [_threshold(d, ru, compare=True) + "."]
    if all(sides):
        cosine = _number(d["cosine_similarity"])
        sections.append(
            f"Косинусное сходство по характерной лексике — **{cosine}**. "
            "Эта оценка отражает пересечение списков слов. "
            "По ней нельзя судить о сходстве стилей в целом." if ru else
            f"Cosine similarity of signature vocabulary is **{cosine}**. "
            "This measures overlap in selected words. It cannot establish overall stylistic similarity."
        )
        shared = d.get("shared_high_affinity", [])
        if not isinstance(shared, list) or len(shared) != d["entities"][0]["shared_high_affinity"]:
            raise ValueError("missing shared words")
        if shared:
            sections.append("### Общие слова · rel_freq (×)" if ru else
                            "### Shared words · rel_freq (×)")
            sections.append(md_table(
                ["Слово" if ru else "Word", *(n.replace("|", "\\|") for n in names)],
                [[_label(r["word"]), _number(r["affinity_1"]), _number(r["affinity_2"])]
                 for r in shared],
            ))
        else:
            sections.append("Общих маркеров не найдено." if ru else "No shared markers were found.")
    for name, rows, side in zip(names, sides, (d["author1"], d["author2"])):
        used, matched = side.get("books_aggregated"), side.get("books_matched")
        if type(used) is int and type(matched) is int and 0 < used <= matched:
            scope = (f"В расчёте учтено книг из англоязычной выборки SPGC — {used} из {matched}." if ru else
                     f"Counts cover {used} of {matched} books in the English SPGC sample.")
        else:
            scope = ("Подсчёт ограничен книгами англоязычной выборки SPGC с доступной статистикой." if ru else
                     "Counts cover books with available statistics in the English SPGC sample.")
        sections.extend(["### " + name, scope, _table(rows, ru)])
    return sections


def _filtered_comparison(plan: QueryPlan, results: list[ToolResult], ru: bool) -> list[str] | None:
    """Join independent POS-filtered lists by selector, even after partial failure."""
    authors = [plan.entities.author_regex, *plan.entities.multi_author_regex]
    pos = plan.entities.pos_filter
    if (not pos or len(set(authors)) < 2
            or any("per-author" not in note for note in plan.render_notes)
            or any(s.tool != "affinity_by_author" or s.args.get("pos_filter") != pos
                   for s in plan.steps)
            or any(r.tool != "affinity_by_author" for r in results)):
        return None
    sections, lists = [], []
    for author in authors:
        matches = [r for r in results if r.query.get("author_regex") == author]
        r = matches[0] if len(matches) == 1 else None
        if (r and r.ok and r.query.get("pos_filter") == pos and r.data_validity != DataValidity.BROKEN
                and all(w.code in {"under_filled", "empty_top"} for w in r.warnings)):
            try:
                side = _single(r, ru)
                words = {row["word"] for row in r.data.get("top", [])}
            except (AttributeError, KeyError, TypeError, ValueError, OverflowError):
                pass
            else:
                sections.extend(side)
                lists.append(words)
                continue
        sections.extend(["### " + _author(author),
                         "Не удалось подтвердить данные по этому автору." if ru else
                         "Could not verify this author's results."])
    if not lists:
        return None
    if len(lists) == len(authors) and all(lists):
        shared = sorted(set.intersection(*lists))
        if shared:
            sections.append(("Общие слова в показанных списках — " if ru else
                             "Words shared by the displayed lists — ") + ", ".join(map(_label, shared)) + ".")
        else:
            sections.append("В показанных списках нет общих слов." if ru else
                            "The displayed lists have no words in common.")
    return sections


def _keyness(plan: QueryPlan, results: list[ToolResult], ru: bool) -> str | None:
    if plan.intent not in {"book_vocab", "author_vocab", "author_compare"}:
        return None
    if plan.intent == "author_compare" and plan.entities.pos_filter:
        sections = _filtered_comparison(plan, results, ru)
        return _format_keyness(sections, ru) if sections else None
    if plan.render_notes or [s.tool for s in plan.steps] != [r.tool for r in results]:
        return None
    if any(not r.ok or not isinstance(r.data, dict)
           or r.data_validity == DataValidity.BROKEN
           or any(w.code not in {"under_filled", "empty_top", "author1_empty", "author2_empty"}
                  for w in r.warnings) for r in results):
        return None
    tools = tuple(r.tool for r in results)
    if plan.intent == "book_vocab" and tools in {
        ("affinity_by_book",), ("find_book", "affinity_by_book"),
    }:
        if len(results) == 2:
            lookup = results[0].data
            if lookup["total_matches"] != 1 or lookup["first_id"] != results[1].data["pg_id"]:
                return None
        sections = _single(results[-1], ru)
    elif plan.intent == "author_vocab" and tools == ("affinity_by_author",):
        if plan.entities.multi_author_regex:
            return None
        sections = _single(results[0], ru)
    elif plan.intent == "author_compare" and tools in {
        ("compare_authors",), ("author_metadata", "author_metadata", "compare_authors"),
    }:
        if len(plan.entities.multi_author_regex) > 1 or plan.entities.pos_filter:
            return None
        sections = _compare(results, ru)
    else:
        return None
    return _format_keyness(sections, ru)


def _sorted_words(plan: QueryPlan, results: list[ToolResult], ru: bool) -> str:
    """The same rows and values in the requested order."""
    from scripts.v2.planner.word_lists import sorted_result
    result, = results
    spec = plan.entities.raw_misc["_sort"]
    ordered = sorted_result(plan, result)
    heading, _, table, *notes = _single(ordered, ru)
    book = result.tool == "affinity_by_book"
    column = {
        "log_ratio": "LogRatio", "g2": "G²", "rel_freq": "rel_freq",
        "corpus_count": "числу вхождений в корпусе" if ru else "corpus count",
        "scope_count": (("числу вхождений в книге" if book else "числу вхождений у автора") if ru else
                        ("count in the book" if book else "count by the author")),
        "word": "алфавиту" if ru else "word",
    }[spec["by"]]
    if ru:
        order = "по убыванию" if spec["desc"] else "по возрастанию"
        note = (f"Сортировка по {column}" + (", " + order if spec["by"] != "word" else
                ", в обратном порядке" if spec["desc"] else "") + ". Набор слов и значения прежние.")
    else:
        note = f"Sorted by {column}, {'descending' if spec['desc'] else 'ascending'}. The words and values are unchanged."
    return _format_keyness([heading, note, table, *notes], ru)


def _format_keyness(sections: list[str], ru: bool) -> str:
    if any(s.startswith("|") for s in sections):
        sections.append(
            "G² показывает статистическую значимость различия, LogRatio — размер эффекта "
            "относительно остальной части корпуса. rel_freq показывает, во сколько раз "
            "нормированная частота отличается от средней по всему корпусу." if ru else
            "G² measures statistical significance and LogRatio measures effect size "
            "against the rest of the corpus. rel_freq is the normalized frequency "
            "divided by its whole-corpus counterpart."
        )
    return "\n\n".join(sections)


def _name_key(value: str) -> str:
    """Compare literal PG names in either order, retaining every initial."""
    if not isinstance(value, str):
        return ""
    # PG expands initials in parentheses, e.g. Wodehouse, P. G. (Pelham Grenville).
    value = re.sub(r"(?<=\.)\s+\([\w' -]+\)$", "", value.strip()).replace("’", "'").casefold()
    if not value or any(not ch.isalpha() and ch not in " .,'-" for ch in value):
        return ""
    first, comma, rest = value.partition(",")
    if comma:
        # PG can append a title, e.g. "Tolstoy, Leo, graf". Retain the
        # qualifier as part of the identity instead of dropping it.
        given, extra, title = rest.partition(",")
        if not first.strip() or not given.strip() or extra and (not title.strip() or "," in title):
            return ""
        value = given + (", " + title if extra else "") + " " + first
    return " ".join(value.replace(".", " ").split())


def _reading_name(selector: str) -> str:
    name = selector.removeprefix("^").removesuffix("$").replace(r"\.", ".")
    name = name.replace(r"\(", "(").replace(r"\)", ")")
    if not selector.startswith("^") or not _name_key(name.removesuffix(",")):
        raise ValueError("Invalid author")
    return name


def _reading_heading(name: str, ru: bool) -> str:
    return ("**Автор — " if ru else "**Author — ") + _label(name) + "**"


def _reading_pool(pool: list, selector: str) -> list:
    """Never evaluate a selector as a regex, or combine distinct namesakes."""
    name = _reading_name(selector)
    key = _name_key(name.removesuffix(","))
    surname, comma, given = name.partition(",")
    # The resolver shortens dominant names to one token, e.g. ^Doyle, Arthur.
    # Require a word boundary, the full surname and a single consistent author.
    prefix = comma and not selector.endswith("$") and len(_name_key(given).split()) <= 1
    family, first = _name_key(surname), _name_key(given)
    found = []
    seen = set()
    authors = set()
    for row in pool:
        if not isinstance(row, dict):
            continue
        pg = row.get("id")
        if not isinstance(pg, str) or not re.fullmatch(r"PG[1-9][0-9]*", pg):
            continue
        if pg in seen:
            raise ValueError("Duplicate edition")
        seen.add(pg)
        author = row.get("author")
        actual = _name_key(author)
        if not actual:
            continue
        if actual != key:
            if not prefix or not actual.endswith(" " + family):
                continue
            if "," in author and _name_key(author.partition(",")[0]) != family:
                continue
            if first and not actual.startswith((first + " ", first + ",")):
                continue
        authors.add(actual)
        found.append(row)
    if len(authors) != 1:
        raise ValueError("Unconfirmed author")
    return found


def _scores(results: list[ToolResult], ids: set[str], author_key: str = "") -> dict[str, tuple[float, str]]:
    """Never join by position. Ignore failed, missing, conflicting or unrelated scores."""
    seen = set()
    scores = {}
    for r in results:
        pg = r.query.get("pg_id")
        if pg not in ids:
            continue
        if pg in seen:
            scores.pop(pg, None)
            continue
        seen.add(pg)
        if (not r.ok or not isinstance(r.data, dict) or r.warnings
                or r.data.get("pg_id") != pg or r.data.get("id", pg) != pg
                or r.data_validity == DataValidity.BROKEN or r.data.get("user_uploaded")):
            continue
        if author_key and "author" in r.data and _name_key(r.data["author"]) != author_key:
            continue
        ease = r.data.get("flesch_reading_ease")
        cefr = r.data.get("cefr_heuristic")
        if type(ease) not in (int, float) or not isfinite(ease) or not isinstance(cefr, str):
            continue
        band = cefr.partition(" (")[0]
        if band in {"A2", "B1", "B1-B2", "B2", "C1", "C2+"}:
            scores[pg] = (ease, band)
    return scores


def _reading(plan: QueryPlan, books: dict[str, list[str]], results: list[ToolResult],
             ru: bool, author_key: str = "") -> list[str]:
    from scripts.v2.planner.builders.learning import _CEFR_BANDS, _LEVEL_BANDS, learning_book_cefr

    e = plan.entities
    target = learning_book_cefr(e)
    levels = _CEFR_BANDS[target] if target else _LEVEL_BANDS.get(e.level)
    scores = _scores(results, set(books), author_key)
    # Rank by ease, preserving download order for ties. Prefer an exact
    # match over a boundary band even when that boundary is easier.
    ordered = sorted((pg for pg in books if pg in scores), key=lambda pg: -scores[pg][0])
    if e.exclude_archaic:
        eligible = [pg for pg in ordered if scores[pg][1] != "C2+"]
    else:
        eligible = ordered
    candidates = [pg for pg in eligible if not levels or scores[pg][1] in levels]
    exact = [pg for pg in candidates if not target or scores[pg][1] == target]
    picks = exact[:e.top_n or 5]
    ranked = bool(author_key and target)
    bands = ("A1", "A2", "B1", "B1-B2", "B2", "C1", "C2", "C2+")
    boundary = [pg for pg in eligible if scores[pg][1] == "B1-B2" and target in ("B1", "B2")]
    easier = []
    if ranked:
        # Prefer the nearest lower band. Retain the ease ordering within it.
        easier = [pg for pg in eligible if pg not in boundary and
                  bands.index(scores[pg][1]) < bands.index(target)]
        easier.sort(key=lambda pg: -bands.index(scores[pg][1]))
    priority = exact + boundary + easier if ranked else picks + candidates
    display = ordered + [pg for pg in books if pg not in scores]
    if e.top_n:
        # Score the full pool before limiting visible results.
        display = list(dict.fromkeys(priority + eligible + display))[:e.top_n]
    notes = []
    if picks:
        title = books[picks[0]][0]
        if ranked:
            notes.append(f"В выборке есть точное совпадение с уровнем {target}." if ru else
                         f"The sample contains an exact match for {target}.")
        notes.append(f"Начните с **{title}**." if ru else f"Start with **{title}**.")
    elif not scores:
        notes.append("Оценить сложность этих книг не удалось." if ru else
                     "No reliable readability scores were available.")
    elif not eligible:
        notes.append("Все оценённые книги попали в исключённую категорию." if ru else
                     "All rated books fell into the excluded category.")
    elif ranked:
        notes.append(f"Среди оценённых книг нет точного совпадения с уровнем {target}." if ru else
                     f"No exact match for {target} among the rated books.")
        if boundary and boundary[0] in display:
            title = books[boundary[0]][0]
            notes.append(f"Пограничный вариант — **{title}** (B1-B2)." if ru else
                         f"Borderline option — **{title}** (B1-B2).")
        if easier and easier[0] in display:
            title, level = books[easier[0]][0], scores[easier[0]][1]
            notes.append(f"Для более лёгкого чтения попробуйте **{title}** ({level})." if ru else
                         f"For an easier read, try **{title}** ({level}).")
    else:
        notes.append("Среди оценённых книг нет точного совпадения с заданным уровнем." if ru else
                     "No rated book matched your level exactly.")
    rows = []
    for pg in display:
        if pg not in scores:
            rows.append([*books[pg], "—", "—", "Нет оценки" if ru else "Unrated"])
            continue
        ease, band = scores[pg]
        if pg in picks:
            status = "**Рекомендую**" if ru else "**Recommended**"
        elif pg in exact:
            status = "Подходит" if ru else "Match"
        elif ranked and pg in boundary:
            status = "Пограничный уровень" if ru else "Borderline"
        elif ranked and pg in easier:
            status = f"Легче {target}" if ru else f"Easier than {target}"
        elif ranked and pg in eligible:
            status = f"Сложнее {target}" if ru else f"Harder than {target}"
        elif pg in candidates:
            status = "Соседний уровень" if ru else "Nearby level"
        elif pg not in eligible:
            status = "Исключено" if ru else "Excluded"
        else:
            status = "Другой уровень" if ru else "Other level"
        rows.append([*books[pg], band, str(ease), status])
    headers = (["Название", "Автор", "Скачивания", "CEFR", "Flesch", "Выбор"] if ru else
               ["Title", "Author", "Downloads", "CEFR", "Flesch", "Selection"])
    notes.append(md_table(headers, rows))
    notes.append("CEFR — примерная оценка по фрагменту текста. Чем выше Flesch, тем легче читать."
                 if ru else "CEFR is estimated from a text sample. Higher Flesch scores mean easier reading.")
    if e.exclude_archaic:
        notes.append("Для условия «без архаизмов» из рекомендаций исключена категория C2+. Архаизмы отдельно по словам не проверялись."
                     if ru else "Archaic words were not checked individually. C2+ is excluded from recommendations.")
    return notes


def _ranked_books(plan: QueryPlan, results: list[ToolResult], ru: bool, *,
                  table_only: bool = False) -> str | dict | None:
    from scripts.v2.planner.builders.learning import learning_book_cefr

    e, source = plan.entities, results[0]
    learning = plan.intent == "learning_books"
    reader = (e.raw_misc or {}).get("reader") if learning else None
    if (not plan.steps or source.tool not in {"top_books_by_downloads", "top_books_by_country"}
            or plan.steps[0].tool != source.tool or e.multi_author_regex):
        return None
    # Independent book_readability calls can represent an unrelated
    # comparison. Only consume the explicit ranked-candidate fan-out.
    if learning:
        if (len(plan.steps) < 2 or len(results) > len(plan.steps)
                or any(s.tool != "book_readability" or s.depends_on != [0]
                       or s.inject_result_as != f"pg_id@{i}" for i, s in enumerate(plan.steps[1:]))
                or any(r.tool != "book_readability" for r in results[1:])):
            return None
    elif len(results) != 1 or len(plan.steps) != 1:
        return None
    if source.warnings or source.data_validity == DataValidity.BROKEN:
        return None
    args = plan.steps[0].args
    country = args.get("country")
    if bool(country) != (source.tool == "top_books_by_country") or country != e.country:
        return None
    scope = ""
    if learning and e.author_regex:
        scope = _reading_heading(_reading_name(e.author_regex).removesuffix(","), ru) + "\n\n"
    if not source.ok:
        if country and source.error and source.error.type == "not_found":
            return scope + (
                f"Нет разметки авторов по стране {_label(country)}. Подборка не составлена." if ru else
                f"Author location data for {_label(country)} is unavailable. No books were selected.")
        return None
    d = source.data
    if (d.get("country") != country or d.get("author_regex") != e.author_regex
            or d.get("author_regex") != args.get("author_regex") or d.get("lang") != args["lang"]):
        return None
    pool = d.get("top", [])
    if not isinstance(pool, list) or len(pool) > args["top"]:
        return None
    if reader is not None:
        excluded = set(reader["read"])
        if (args.get("for_reading") is not True or args["lang"] != "en" or args["top"] != 10
                or not isinstance(d.get("top"), list) or set(args.get("exclude_pg_ids", [])) != excluded
                or any(source.query.get(k) != args.get(k)
                       for k in ("lang", "top", "for_reading", "author_regex", "country"))
                or any(not isinstance(row, dict) or not isinstance(row.get("id"), str)
                       or not re.fullmatch(r"PG[1-9][0-9]{0,8}", row["id"]) or row["id"] in excluded
                       or not isinstance(row.get("title"), str) or not row["title"].strip()
                       or row.get("author") is not None and not isinstance(row["author"], str)
                       for row in pool)
                or len({row["id"] for row in pool}) != len(pool)):
            return None
    author_key = ""
    if learning and e.author_regex:
        if ("top" not in d or source.query.get("author_regex") != e.author_regex
                or args["lang"] != (e.lang_hint or "en")):
            return None
        if pool:
            pool = _reading_pool(pool, e.author_regex)
            author_key = _name_key(pool[0]["author"])
    if not pool:
        if reader is not None:
            return scope + ("В проверенной части каталога нет доступных изданий вне списка прочитанных."
                            if ru else "No available editions outside your read list in this catalogue sample.")
        if country:
            return scope + ("Среди авторов с разметкой страны подходящих книг не найдено." if ru else
                            "No books matched among authors with a country tag.")
        return scope + ("По этим условиям книг не найдено." if ru else "No books matched these filters.")
    books = {}
    for row in pool:
        pg = row.get("id") if isinstance(row, dict) else None
        if not isinstance(pg, str) or not pg.strip() or pg in books:
            continue
        if not pg.startswith("PG"):
            return None
        books[pg] = [_label(safe_str(row.get("title"), default=pg)),
                     _label(safe_str(row.get("author"))), _number(row["downloads"])]
    if not books:
        return ("Нет книг с подтверждённым идентификатором издания." if ru else
                "No books had a confirmed edition ID.")
    heading = "Книги по числу скачиваний" if ru else "Books by downloads"
    if learning:
        heading = "Что почитать" if ru else "Reading suggestions"
        if reader is not None:
            heading = "Персональная подборка" if ru else "Personal reading suggestions"
        target = learning_book_cefr(e) or e.level
        if target:
            heading += " · " + _label(target)
    sections = [_reading_heading(pool[0]["author"], ru)] if author_key else []
    sections.append(f"### {heading} · {_label(d['lang'])}")
    if author_key and len(pool) < len(d["top"]):
        sections.append("Пропущены книги без подтверждённого издания или авторства." if ru else
                        "Books with unconfirmed editions or authorship were omitted.")
    if len(books) < len(pool):
        sections.append("Повторы и строки без идентификатора издания пропущены." if ru else
                        "Duplicates and rows without an edition ID were skipped.")
    if learning:
        sections.append(f"Книг в выборке по числу скачиваний — {len(books)}." if ru else
                        f"Books sampled by download rank — {len(books)}.")
    elif len(books) < args["top"]:
        sections.append(f"Найдено книг — {len(books)} из {_number(args['top'])}." if ru else
                        f"Found {len(books)} of {_number(args['top'])} requested books.")
    if e.top_n and e.top_n > args["top"]:
        limit = _number(args["top"])
        sections.append(f"Подборка ограничена. Максимум книг — {limit}." if ru else
                        f"This selection is limited to {limit} books.")
    if country:
        sections.append(f"Страна автора — {_label(country)}. Учитываются только авторы с разметкой страны."
                        if ru else f"Only authors tagged with country {_label(country)} are included.")
    if e.year_from or e.year_to:
        sections.append("Период издания не проверялся." if ru else "Publication years were not filtered.")
    if reader is not None:
        from scripts.v2.reader_evidence import rank_editions, reader_sections
        scores = _scores(results[1:], set(books), author_key)
        authors = {r["id"]: r.get("author") for r in pool}
        for result in results[1:]:
            pg = result.query.get("pg_id")
            if pg in scores and result.data.get("author") and authors.get(pg):
                if _name_key(result.data["author"]) != _name_key(authors[pg]):
                    scores.pop(pg)
        table = rank_editions(e, pool, results[1:], scores)
        if table_only:
            return table
        sections.extend(reader_sections(e, books, table, ru))
    elif learning and d["lang"] == "en":
        sections.extend(_reading(plan, books, results[1:], ru, author_key))
    else:
        if learning or e.level or e.cefr:
            sections.append("Уровень CEFR для этой выборки не проверялся." if ru else
                            "CEFR levels were not checked for these books.")
        if e.exclude_archaic:
            sections.append("Условие «без архаизмов» не проверялось." if ru else "Archaic words were not checked.")
        headers = ["Название", "Автор", "Скачивания"] if ru else ["Title", "Author", "Downloads"]
        sections.append(md_table(headers, list(books.values())))
    return "\n\n".join(sections)


def _timeline(args: dict, result: ToolResult, ru: bool) -> str:
    """Only validated, non-overlapping decades. Never interpolate missing rows."""
    d, q = result.data, result.query
    word = args["word"].strip().lower()
    requested, basis = args.get("basis", "auto"), d["basis"]
    fallback = requested == "pub_year" and basis == "auto" and d.get("basis_originally_requested") == requested
    if (q["word"].strip().lower() != word or d["word"] != word
            or q.get("basis", "auto") != requested or (requested != basis and not fallback)
            or any(obj.get("bucket_years") != 10 for obj in (args, q, d))
            or any(w.code not in {"sparse_timeline", "basis_auto_fallback"} for w in result.warnings)):
        raise ValueError("timeline scope")
    axis = {
        "auto": ("Использован год издания, а при его отсутствии — год рождения автора плюс тридцать лет.",
                 "Publication year where available, otherwise the author’s birth year plus thirty years."),
        "birth": ("Приближённая датировка — год рождения автора плюс тридцать лет.",
                  "Dates are estimated from the author’s birth year plus thirty years."),
        "pub_year": ("Учтены только книги с известным годом издания.",
                     "Only books with a known publication year are included."),
    }[basis][0 if ru else 1]
    parts = [("### Частота слова " if ru else "### Frequency of ") + _label(word)]
    if fallback:
        parts.append("Недостаточно данных только по датам издания. Использована смешанная датировка." if ru else
                     "Publication dates alone gave insufficient evidence. Mixed dating is used instead.")
    parts.append(axis)
    parts.append("Частота на миллион токенов рассчитана по всем токенам каждого периода. "
                 "Показаны десятилетия с данными как минимум по трём книгам." if ru else
                 "Rates use all tokens in each decade, per million. At least three books per decade are required.")
    rows, gaps = [], []
    previous = None
    for b in d["timeline"]:
        start, end, books = b["bucket_start"], b["bucket_end"], b["books"]
        total, count = b["total_tokens"], b["occurrences"]
        if (any(type(x) is not int for x in (start, end, books, total, count))
                or not 1500 <= start <= 2030 or start % 10 or end != start + 9
                or books < 3 or total < books or not 0 <= count <= total
                or previous is not None and start <= previous
                or b["per_million"] != round(1_000_000 * count / total, 2)):
            raise ValueError("invalid timeline bucket")
        if previous is not None and start > previous + 1:
            gaps.append(f"{previous + 1}–{start - 1}")
        previous = end
        rows.append([f"{start}–{end}", str(books), str(total), str(count), _number(b["per_million"])])
    if len(rows) < 3:
        parts.append("Мало периодов для оценки динамики." if ru else "Too few periods to infer a trend.")
    if gaps:
        parts.append(("Нет наблюдений за " if ru else "No observations for ") + ", ".join(gaps)
                     + (". Частота неизвестна." if ru else ". The frequency is unknown."))
    headers = (["Десятилетие", "Книг", "Токенов", "Вхождений", "На миллион"] if ru else
               ["Decade", "Books", "Tokens", "Occurrences", "Per million"])
    parts.append(md_table(headers, rows) if rows else ("Нет данных." if ru else "No data."))
    return "\n\n".join(parts)


def _period_words(args: dict, result: ToolResult, ru: bool) -> str:
    d, q = result.data, result.query
    start, end = args["year_from"], args["year_to"]
    used, matched, cap = d["books_used"], d["books_matched"], d["max_books"]
    if (any(type(x) is not int for x in (start, end, used, matched, cap, args["top"]))
            or start > end or not 0 < used <= min(matched, cap)
            or d["books_capped"] is not (matched > cap)
            or any(q.get(k) != v for k, v in args.items())
            or d["n"] != 1 or d["author_regex"] != ".*" or d.get("pos_filter")
            or q.get("semantic_class") or result.warnings):
        raise ValueError("period scope")
    parts = [f"### {start}–{end}",
             ("Период определён приблизительно по году творческой активности — год рождения автора плюс "
              "тридцать лет. Фильтр применяется к авторам. Дата издания книги может отличаться." if ru else
              "The period uses the author’s birth year plus thirty years as an estimate of writing activity. "
              "The publication year may differ."),
             (f"Под фильтр попало книг — {matched}. В подсчёт вошло {used}." if ru else
              f"Books matching the filter — {matched}. Books counted — {used}.")]
    if matched > cap:
        parts.append(f"Из подходящих книг отобраны первые {cap} по числу скачиваний." if ru else
                     f"The sample was limited to the {cap} most downloaded matching books.")
    parts.append("Ранжирование по числу вхождений без стоп-слов. Степень характерности для эпохи "
                 "относительно других периодов не измерялась." if ru else
                 "Ranked by raw counts excluding stop words. Distinctiveness against other periods was not measured.")
    rows = []
    for item in d["top"]:
        count = item["count"]
        if type(count) is not int or count < 1 or (rows and count > int(rows[-1][1])):
            raise ValueError("period count")
        rows.append([_label(item["ngram"]), str(count)])
    if not rows or len(rows) > args["top"]:
        raise ValueError("period rows")
    parts.append(md_table(["Слово", "Вхождений"] if ru else ["Word", "Occurrences"], rows))
    return "\n\n".join(parts)


def _temporal(plan: QueryPlan, result: ToolResult, ru: bool) -> str | None:
    step = plan.steps[0]
    a = step.args
    if not result.ok or plan.render_notes or step.tool != result.tool:
        return None
    try:
        if result.data_validity == DataValidity.BROKEN:
            raise ValueError("broken data")
        if (plan.intent == "word_timeline" and step.tool == "word_freq_timeline"
                and a.get("bucket_years") == 10 and not plan.entities.year_from and not plan.entities.year_to):
            return _timeline(a, result, ru)
        if (plan.intent == "period_vocab" and step.tool == "top_ngrams_by_author"
                and a.get("n") == 1 and a.get("author_regex") == ".*" and a.get("year_from")
                and a.get("year_to") and not a.get("pos_filter") and not a.get("country")):
            return _period_words(a, result, ru)
    except (KeyError, AttributeError, TypeError, ValueError, OverflowError):
        return "Не удалось подтвердить данные за период." if ru else "Could not verify the period data."
    return None


def _word_card(plan, results, token, unavailable, ru):
    """B114. Bind each facet to the requested word and its own source."""
    word = plan.entities.word

    def facet(i, field):
        if i >= len(results):
            return {}
        r = results[i]
        if (not r.ok or not isinstance(r.data, dict) or r.data.get("error")
                or r.data_validity == DataValidity.BROKEN
                or any(not isinstance(v, str) or v.casefold() != word.casefold()
                       for v in (plan.steps[i].args.get(field), r.query.get(field), r.data.get(field)))):
            return {}
        return r.data

    search, annotation, origin = facet(0, "query"), facet(1, "word"), facet(2, "word")
    matches = search.get("matches")
    examples = []
    seen = set()
    for row in matches if isinstance(matches, list) else []:
        if not isinstance(row, dict) or row.get("language_unverified"):
            continue
        snippet = row.get("snippet")
        if not isinstance(snippet, str) or snippet in seen or not (hit := token.search(snippet)):
            continue
        seen.add(snippet)
        # A semantic result may be an entire passage. Keep a literal excerpt.
        excerpt = snippet[max(0, hit.start() - 140):hit.end() + 140]
        title = row.get("title")
        if not isinstance(title, str) or not title.strip():
            title = row.get("pg_id")
        source = f"\n\n*{_label(title)}*" if isinstance(title, str) and title.strip() else ""
        examples.append("> " + _label(excerpt) + source)
        if len(examples) == 3:
            break

    chain = origin.get("family_chain")
    families = ([v for v in chain if isinstance(v, str) and re.fullmatch(r"[a-zA-Z_-]+", v)]
                if isinstance(chain, list) else [])
    primary = origin.get("primary_family")
    if isinstance(primary, str) and re.fullmatch(r"[a-zA-Z_-]+", primary) and primary not in families:
        families.append(primary)
    if not examples and not families:
        return unavailable

    def field(*keys):
        for key in keys:
            v = annotation.get(key)
            if isinstance(v, str) and safe_str(v, default=""):
                return _label(v)
        return ""

    missing = "не указано" if ru else "not provided"
    parts = [f"### {_label(word)}"]
    if annotation.get("propn_gate") or annotation.get("proper_noun"):
        parts.append("имя собственное (вероятно топоним/персонаж)" if ru else
                     "Proper name (likely a place or character).")
    else:
        translation = field("translation_ru", "translation")
        caveat = (" (перевод сгенерирован моделью, не словарём)" if ru else
                  " (model-generated translation, not a dictionary entry)")
        parts.append(("Перевод — " if ru else "Russian translation — ") +
                     (translation + caveat if translation else missing))
        parts.append(("Определение на английском — " if ru else "Definition — ") +
                     (field("definition_en", "definition") or missing))
        pos = "Часть речи" if ru else "Part of speech"
        parts.append(f"IPA — {field('ipa') or missing} · {pos} — {field('pos', 'pos_tag') or missing}")
    if examples:
        parts.extend(["**Примеры из корпуса**" if ru else "**Corpus examples**", *examples])
    if families:
        parts.append(("Этимология — " if ru else "Etymology — ") +
                     ", ".join(_label(v.replace("_", " ")) for v in families))
    else:
        parts.append("Этимологии этого слова в данных корпуса нет" if ru else
                     "No etymology is available in the corpus for this word.")
    return "\n\n".join(parts)


def _word_meaning(plan: QueryPlan, results: list[ToolResult], ru: bool) -> str | None:
    word = plan.entities.word
    if not word:
        return None
    unavailable = (f"Не удалось подтвердить значение слова «{_label(word)}». Проверьте написание или уточните контекст."
                   if ru else f"Could not verify the meaning of “{_label(word)}”. Check its spelling or provide context.")
    example = (plan.entities.raw_misc or {}).get("usage_example")
    token = re.compile(r"(?<!\w)" + re.escape(word) + r"(?!\w)", re.I)
    if example and len(results) == len(plan.steps) == 1:
        r = results[0]
        if (r.tool != "enrich_word" or not r.ok or r.query.get("word") != word
                or r.data_validity == DataValidity.BROKEN or not isinstance(r.data, dict)
                or r.data.get("propn_gate") or not token.search(example)
                or plan.steps[0].args.get("contexts") != [example]):
            return unavailable
        value = r.data.get("translation_ru") if ru else r.data.get("definition_en")
        if not value:
            return unavailable
        return (f"В этом предложении **{_label(word)}** означает «{_label(value)}». "
                "Перевод предложен моделью с учётом контекста." if ru else
                f"**{_label(word)}** — {_label(value)}\n\nThis is a model-generated interpretation.")
    bundle = ["hybrid_search", "enrich_word", "word_etymology"]
    if ([s.tool for s in plan.steps] == bundle
            and [r.tool for r in results] == bundle[:len(results)]):
        # A semantic neighbour alone is no proof the requested word exists,
        # even if the budget expired before the optional etymology lookup.
        search = results[0]
        if not search.query and isinstance(search.data, dict) and any(
                isinstance(m, dict) and token.search(str(m.get("snippet") or ""))
                for m in search.data.get("matches") or []):
            return None  # Unscoped legacy search does not carry a verifiable word card.
        return _word_card(plan, results, token, unavailable, ru)
    return None


def _edition_examples(plan: QueryPlan, result: ToolResult, ru: bool) -> str:
    pg, word = plan.entities.book_id, plan.entities.word
    unavailable = ("Не удалось подтвердить примеры в указанном издании." if ru else
                   "Could not verify examples in this edition.")
    if (not pg or not word or not result.ok or result.warnings or result.tool != "hybrid_search"
            or result.data_validity == DataValidity.BROKEN or not isinstance(result.data, dict)
            or any(obj.get("pg_id") != pg or obj.get("query") != word
                   for obj in (plan.steps[0].args, result.query, result.data))):
        return unavailable
    matches = result.data.get("matches", [])
    if not isinstance(matches, list) or result.data.get("lexical_n") != len(matches):
        return unavailable
    if not matches:
        return (f"В издании {pg} слово «{_label(word)}» не найдено." if ru else
                f"No occurrences of “{_label(word)}” in {pg}.")
    if any(not isinstance(m, dict) or m.get("pg_id") != pg or not m.get("snippet")
           for m in matches):
        return unavailable
    title = _label(matches[0].get("title") or pg)
    header = f"### {title} · {_label(word)}"
    return "\n\n".join([header, *["> " + _label(m["snippet"]) for m in matches]])


def _most_frequent(plan: QueryPlan, result: ToolResult, ru: bool) -> str | None:
    step, = plan.steps
    a, d = step.args, result.data
    if (not result.ok or result.tool != step.tool or a.get("n") != 1 or a.get("top") != 1
            or a.get("pos_filter") or any(result.query.get(k) != v for k, v in a.items())
            or d["pg_id"] != a["pg_id"] or d["n"] != 1 or d.get("pos_filter")
            or not d.get("unfiltered_top_one")):
        return None
    title = _label(d.get("title") or d["pg_id"])
    lead = (f"Самое частое слово в книге «{title}»" if ru else f"Most frequent word in “{title}”")
    rows = [(lead, d["unfiltered_top_one"])]
    if d.get("top"):
        rows.append(("Без стоп-слов" if ru else "Excluding stop words", d["top"][0]))
    parts = [f"### {title} · {_label(d['pg_id'])}"]
    for label, row in rows:
        count = row["count"]
        if type(count) is not int or not 0 < count <= d["book_tokens"]:
            raise ValueError("Unverified book count")
        units = "вхождений" if ru else "occurrences"
        parts.append(f"{label} — **{_label(row['ngram'])}**, {units} — {_number(count)}.")
    return "\n\n".join(parts)


def _style_comparison(plan: QueryPlan, results: list[ToolResult], ru: bool) -> str:
    """Render the filtered Burrows rows, not the truncated view or scale examples."""
    from scripts.v2.planner.builders.author import _burrows_selector
    from scripts.v2.planner.research import _pivot_scope

    e = plan.entities
    step, = plan.steps
    result, = results
    if (not result.ok or result.warnings or result.tool != "author_influences"
            or step.tool != result.tool or e.multi_author_regex or not e.author_regex
            or result.source_info and result.source_info.has_user_uploads
            or result.data_validity in (DataValidity.BROKEN, DataValidity.PARTIAL)):
        raise ValueError("Incomplete style comparison")
    top = step.args["top"]
    selector = _burrows_selector(e.author_regex)
    if (type(top) is not int or top <= 0 or top != (e.top_n or 10)
            or step.args["author_regex"] != selector or result.query.get("author_regex") != selector
            or result.query.get("top") != top):
        raise ValueError("Inconsistent style query")

    data = result.data
    pivot, count, rows = data["pivot_author"], data["pivot_books_in_training"], data["top"]
    # The planner escapes literal initials and often shortens the selector to
    # a surname or one given name. Don't match "Arthurson" for "Doyle, Arthur".
    prefix = re.sub(r"\\([ ().'-])", r"\1", selector.removeprefix("^").removesuffix("$"))
    if (not re.fullmatch(r"[\w .(),’'-]+", prefix)
            or not isinstance(pivot, str) or not re.fullmatch(r"[\w .(),’'-]+", pivot)
            or not pivot.casefold().startswith(prefix.casefold())
            or type(count) is not int or count < 1 or not isinstance(rows, list) or len(rows) > top):
        raise ValueError("Unverified pivot or training sample")
    suffix = pivot[len(prefix):]
    if suffix and (selector.endswith("$") or "," in prefix and suffix[0].isalnum()):
        raise ValueError("Mismatched author name")
    if not rows:
        return (f"Для **{_label(pivot)}** нет данных о близких по стилю авторах." if ru else
                f"No stylistic neighbours are available for **{_label(pivot)}**.")
    if result.data_validity not in (None, DataValidity.OK):
        raise ValueError("Inconsistent style ranking")

    table = []
    seen = {pivot.casefold()}
    previous = 0
    for rank, row in enumerate(rows, 1):
        name, delta, books = row["author"], row["delta"], row["books_in_training"]
        if (not isinstance(name, str) or name.strip().casefold() in seen
                or type(books) is not int or books < 1
                or type(delta) not in (int, float) or not isfinite(delta) or delta < previous):
            raise ValueError("Invalid style ranking")
        seen.add(name.strip().casefold())
        previous = delta
        table.append([str(rank), _label(name), f"{delta:.4f}", str(books)])

    headers = (["Место", "Автор", "Burrows Delta", "Книг в выборке"] if ru else
               ["Rank", "Author", "Burrows Delta", "Books in sample"])
    parts = [
        f"### Сравнение стиля · {_label(pivot)}" if ru else f"### Style comparison · {_label(pivot)}",
        f"Книг в выборке этого автора — {count}." if ru else
        f"Books in the sample for this author — {count}.",
        md_table(headers, table),
        ("Чем меньше Burrows Delta, тем ближе авторы по частоте употребления распространённых слов. "
         "Чем больше значение, тем заметнее различия. Такое сходство не доказывает литературного влияния."
         if ru else
         "A lower Burrows Delta means more similar use of common words. A higher value means greater "
         "differences. Similarity alone does not establish literary influence."),
    ]
    if data.get("similarity_confidence") == "low":
        parts.append("У ближайших авторов почти одинаковые значения Delta. "
                     "Их порядок стоит интерпретировать с осторожностью." if ru else
                     "There is little difference between the lowest Delta values. Treat their order with caution.")
    if e.author_clarify_candidates:
        parts.append("В каталоге есть однофамильцы. Для сравнения выбран автор из заголовка." if ru else
                     "Several authors share this surname. The comparison uses the author in the heading.")
    if plan.intent == "author_closest" and _pivot_scope(e, pivot):
        parts.append("Можно спросить «Какие книги этого автора подойдут мне на B2?»" if ru else
                     "You can ask “Which books by this author are suitable for B2?”")
    return "\n\n".join(parts)


def _book_count(results: list[ToolResult], ru: bool) -> str:
    unavailable = ("Не удалось подтвердить число книг в корпусе." if ru else
                   "The corpus book count could not be verified.")
    if len(results) != 1:
        return unavailable
    result = results[0]
    if (not result.ok or result.tool != "corpus_overview" or result.warnings
            or result.data_validity not in (None, DataValidity.OK)
            or result.query.get("count_only") is not True or not isinstance(result.data, dict)):
        return unavailable
    total, pg, uploads = (result.data.get(key) for key in
                          ("raw_books_available", "raw_books_pg", "raw_books_user_uploads"))
    if any(type(n) is not int or n < 0 for n in (total, pg, uploads)) or total != pg + uploads:
        return unavailable
    if ru:
        return (f"Книг в корпусе — **{total}**. Из Project Gutenberg — {pg}, "
                f"пользовательских загрузок — {uploads}.\n\n"
                "Подсчёт по файлам исходных текстов. Разные издания учитываются отдельно.")
    return (f"Books in the corpus — **{total}**. Project Gutenberg — {pg}, user uploads — {uploads}.\n\n"
            "The count is based on source text files. Separate editions count individually.")


def render_evidence(plan: QueryPlan, results: list[ToolResult], *,
                    question: str = "") -> str | None:
    """Return None for unsupported plans and contracts, retaining the normal renderer."""
    text = question or (plan.entities.raw_misc or {}).get("raw_text")
    if plan.intent == "book_readability_compare" and (plan.entities.raw_misc or {}).get("author_pair"):
        from scripts.v2.pair_evidence import render_pair
        ru = any("а" <= c <= "я" or c == "ё" for c in (text or "").lower())
        return render_pair(plan, results, ru)
    if plan.intent == "learning_books" and "reader" in (plan.entities.raw_misc or {}):
        # Personal requests never fall through to a generic recommendation.
        ru = any("а" <= c <= "я" or c == "ё" for c in (text or "").lower())
        try:
            if (results and isinstance(plan.entities.raw_misc["reader"], dict)
                    and not any(r.source_info and r.source_info.has_user_uploads for r in results)):
                body = _ranked_books(plan, results, ru)
                if body:
                    return body
        except (AttributeError, KeyError, TypeError, ValueError, OverflowError):
            pass
        return ("Не удалось проверить данные для персональной подборки. Рекомендаций нет."
                if ru else "The evidence for your reading list could not be verified. No recommendations are available.")
    if plan.intent in ("author_closest", "author_influences"):
        ru = any("а" <= c <= "я" or c == "ё" for c in (text or "").lower())
        try:
            return _style_comparison(plan, results, ru)
        except (AttributeError, KeyError, TypeError, ValueError, OverflowError, re.error):
            return ("Не удалось проверить данные для сравнения стиля. Подтвердить список авторов нельзя."
                    if ru else "The style comparison could not be verified. No ranking is available.")
    if plan.intent == "learning_books" and plan.entities.author_regex:
        # A mismatched or unavailable author pool must never turn into a
        # speculative recommendation from the general catalogue.
        ru = any("а" <= c <= "я" or c == "ё" for c in (text or "").lower())
        heading = ""
        try:
            name = _reading_name(plan.entities.author_regex).removesuffix(",")
            heading = _reading_heading(name, ru) + "\n\n"
            if results and not any(r.source_info and r.source_info.has_user_uploads for r in results):
                body = _ranked_books(plan, results, ru)
                if body:
                    return body
        except (AttributeError, KeyError, TypeError, ValueError, OverflowError):
            pass
        return heading + ("Не удалось подтвердить выборку для этого автора. Рекомендаций нет." if ru else
                          "Unable to verify the sample for this author. No recommendations are available.")
    if not results or not text or any(r.source_info and r.source_info.has_user_uploads for r in results):
        return None
    ru = any("а" <= c <= "я" or c == "ё" for c in text.lower())
    if (plan.intent == "corpus_meta" and len(plan.steps) == 1
            and plan.steps[0].tool == "corpus_overview" and plan.steps[0].args.get("count_only") is True):
        return _book_count(results, ru)
    if (plan.entities.raw_misc or {}).get("_sort"):
        try:
            return _sorted_words(plan, results, ru)
        except (AttributeError, KeyError, TypeError, ValueError, OverflowError):
            return ("Не удалось заново получить строки этой таблицы, поэтому порядок не изменён. "
                    "Повторите исходный запрос и отсортируйте новый результат." if ru else
                    "The rows of this table are no longer available, so the order is unchanged. "
                    "Repeat the original request and sort the new result.")
    if len(plan.steps) == 1 and plan.steps[0].tool in {"word_usage_reference", "word_freq_timelines"}:
        step = plan.steps[0]
        try:
            result, = results
            if not result.ok or result.tool != step.tool or any(
                    result.query.get(k) != v for k, v in step.args.items()):
                raise ValueError("Unverified list result")
            if step.tool == "word_usage_reference":
                from scripts.v2.tools.words.usage import render_usage
                return render_usage(result.data, step.args["words"], ru)
            from scripts.v2.timeline_render import render_timelines
            if any(result.data.get(k) != v for k, v in result.query.items()):
                raise ValueError("Inconsistent timeline scope")
            return render_timelines(result.data, "ru" if ru else "en")
        except (AttributeError, KeyError, TypeError, ValueError, OverflowError):
            return ("Не удалось проверить частоты для всего списка. Данных для вывода недостаточно."
                    if ru else "Unable to verify frequencies for the full list. Insufficient evidence.")
    try:
        if plan.intent in {"learning", "translate_word_list"}:
            from scripts.v2.word_list_evidence import render_words
            return render_words(plan, results, ru)
        if (len(plan.steps) == len(results) == 1 and plan.steps[0].tool == "top_ngrams_by_book"):
            return _most_frequent(plan, results[0], ru)
        if plan.intent in {"word_timeline", "period_vocab"} and len(plan.steps) == len(results) == 1:
            return _temporal(plan, results[0], ru)
        if (plan.intent == "word_contexts" and plan.entities.book_id
                and len(plan.steps) == len(results) == 1 and plan.steps[0].tool == "hybrid_search"):
            return _edition_examples(plan, results[0], ru)
        if plan.intent == "word_contexts":
            return _word_meaning(plan, results, ru)
        if plan.intent in {"learning_books", "book_recommendation", "book_extremum"}:
            return _ranked_books(plan, results, ru)
        return _keyness(plan, results, ru)
    except (AttributeError, KeyError, TypeError, ValueError, OverflowError):
        # A stale or partial contract must never produce a trusted subset.
        return None
