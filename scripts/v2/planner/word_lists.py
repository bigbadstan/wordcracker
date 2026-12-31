"""Operations on the word list of the selected answer.

Sorting re-reads the same calculation with its saved filters and reorders only
the requested rows. The client never supplies statistics.
"""
from __future__ import annotations

import re
from dataclasses import replace

from scripts.v2.patterns.registry import BOOK_STUDY_WORDS_RE
from .builders._common import QueryPlan
from .entities import extract
from .followups import _clarify
from .plan import build

# Most specific first. «частота в корпусе» must not read as the scope count.
_METRICS = tuple((key, re.compile(pattern, re.I)) for key, pattern in (
    ("log_ratio", r"\blog[\s_-]*ratio\b"),
    ("g2", r"\bg\s*\^?\s*[²2](?!\w)|\blog[\s-]*likelihood\b"),
    ("rel_freq", r"\brel[\s_.]*freq\w*|\bотносительн\w+\s+частот\w*"),
    ("corpus_count", r"\b(?:частот\w*|вхождени\w*|числ\w*|количеств\w*)\b[^.,;]{0,30}\bв\s+корпусе\b|"
                     r"\bcorpus[\s_]count\b"),
    ("scope_count", r"\bвхождени\w*|\bчастот\w*|\b(?:count|frequency)\b"),
    ("word", r"\bалфавит\w*|\balphabet\w*"),
))
_SORT = re.compile(r"\b(?:от|пере)?сортир\w+|\bупорядоч\w+|\b(?:от)?ранжир\w+|\b(?:re-?)?(?:sort|order)\b", re.I)
_LIST_REF = re.compile(
    r"\b(?:эти|этих|их|выбранн\w+|выделенн\w+|спис\w+|таблиц\w+|результат\w*|"
    r"these|those|them|selected|list|table)\b", re.I)
_OTHER_ROWS = re.compile(r"\b(?:книг\w*|романы|авторов|авторы|писател\w+|books?|novels?|authors?|writers?)\b", re.I)
_ASCENDING = re.compile(r"\bвозраста\w+|\bascending\b|\basc\b", re.I)
_DESCENDING = re.compile(r"\bубыва\w+|\bобратн\w+|\bdescending\b|\bdesc\b|\breverse\b", re.I)
_FILLER = re.compile(
    r"\b(?:а|и|теперь|пожалуйста|по|в|порядке|слова|метрике|значению|now|please|by|in|the|words)\b", re.I)
_THIS_BOOK = re.compile(
    r"\bиз\s+(?:(?:этой|этого|данной|данного)(?:\s+(?:же\s+)?(?:книги|книжки|романа|повести|рассказа|текста))?|"
    r"не[её]|него|(?:книги|романа|текста)(?=\s*(?:$|[.,!?]|(?:для|с|на|уровня)\b)))|\bfrom\s+(?:(?:this|the)\s+(?:book|novel|story|text)|it)\b", re.I)


def sort_plan(question: str, words: list[str], scope) -> QueryPlan | None:
    """`scope` is the validated (intent, entities) pair of the active answer."""
    if not _SORT.search(question) or _OTHER_ROWS.search(question):
        return None
    metric = next((key for key, pattern in _METRICS if pattern.search(question)), None)
    rest = question
    for pattern in (_SORT, _ASCENDING, _DESCENDING, _FILLER, *(p for _, p in _METRICS)):
        rest = pattern.sub(" ", rest)
    if not _LIST_REF.search(question) and re.search(r"\w", rest):
        return None  # A new subject. It must not consume the active list.
    label, entity = scope or (None, None)
    named = extract(rest)  # «по G²» on its own resolves to Poe, Edgar Allan
    if named.book_id and (entity is None or named.book_id != entity.book_id):
        return None
    if named.author_regex and (entity is None or not (
            named.author_regex == entity.author_regex or named.author_label == entity.author_label)):
        return None
    if not words:
        if metric not in ("log_ratio", "g2", "rel_freq"):
            return None
        return _clarify(question, "Откройте результат с таблицей слов. Сортировка меняет порядок строк в ней.",
                        "Open a result with a word table first. Sorting reorders its rows.")
    if label not in ("author_vocab", "book_vocab"):
        return _clarify(
            question,
            "Этот список нельзя отсортировать, в нём нет G², LogRatio и частот. "
            "Сортировка работает для таблиц характерных слов автора или книги.",
            "This list has no G², LogRatio or frequencies to sort by. "
            "Sorting works for signature word tables of an author or a book.")
    if metric is None:
        return _clarify(question, "По какому столбцу отсортировать? Доступны G², LogRatio, rel_freq, "
                                  "число вхождений и алфавит.",
                        "Which column should I sort by? Choose G², LogRatio, rel_freq, count or alphabetical order.")
    plan = build(label, entity)
    if plan.needs_clarify or plan.out_of_scope_reason or len(plan.steps) != 1:
        return plan
    descending = bool(_DESCENDING.search(question)) if metric == "word" else not _ASCENDING.search(question)
    plan.entities.raw_misc["_sort"] = {"by": metric, "desc": descending, "words": list(words)}
    return plan


def sorted_result(plan, result):
    """Reorder verified rows. ValueError when the calculation no longer has them."""
    spec = plan.entities.raw_misc["_sort"]
    if not result.ok or result.tool not in ("affinity_by_author", "affinity_by_book"):
        raise ValueError("no source rows")
    by_word = {row["word"].lower(): row for row in result.data.get("top", [])}
    if any(w not in by_word for w in spec["words"]):
        raise ValueError("source rows changed")
    key = spec["by"]
    if key == "scope_count":
        key = "book_count" if result.tool == "affinity_by_book" else "author_count"
    rows = sorted((by_word[w] for w in spec["words"]), key=lambda r: r[key], reverse=spec["desc"])
    return replace(result, data={**result.data, "top": rows, "words": rows,
                                 "top_requested": len(rows), "top_returned": len(rows)})


def book_words_plan(question: str, scope: dict) -> QueryPlan | None:
    """«5 слов из этой книги» uses the edition of the selected answer."""
    if not scope.get("book_id") or not BOOK_STUDY_WORDS_RE.search(question) or not _THIS_BOOK.search(question):
        return None
    entity = extract(question)
    if entity.book_id or entity.book_title or entity.author_regex or entity.multi_book_titles:
        return None  # An explicit title starts its own request.
    return build("learning", replace(entity, book_id=scope["book_id"], book_title=scope.get("book_title")))
