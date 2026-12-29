"""Bounded conversational edits over explicit user constraints and typed results.

Reconstruct only a consecutive chain of edits. Do not merge arbitrary entity
mentions, model prose, unrelated earlier answers or instructions in table cells.
Both transports run the same resolver before asking a model to plan a follow-up.
"""
from __future__ import annotations

import re
from dataclasses import replace

from scripts.v2.lexeme import WORD as _LEXEME
from .builders._common import PlanStep, QueryPlan
from .entities import KNOWN_BOOKS, Entities, extract
from .history import is_repeat_request
from .intent import classify
from .plan import build

_MODERN = re.compile(
    r"\b(?:сейчас|сегодня|ныне|в наши дни|современн\w*|до сих пор|по-прежнему|"
    r"today|nowadays|currently|still|modern|these days|now)\b", re.I)
_USAGE = re.compile(
    r"использу|употреб|в ходу|популярн|актуальн|распростран|частот|встреча|"
    r"\b(?:common|popular|used|use|frequent|frequency|usage|spoken)\b", re.I)
_THESE = re.compile(
    r"\b(?:из (?:этих|них|списка|таблицы)|эти (?:же )?слова|их частот\w*|"
    r"(?:these|those|the above) (?:words|terms)|of (?:these|those|them)|"
    r"from (?:the|this) (?:list|table))\b", re.I)
_TOKEN = re.compile(r"[a-zA-Z]+(?:['’\-][a-zA-Z]+)*")
_EXPLICIT = re.compile(
    r"(?:\b(?:слово|слова|слов|word|words|for)\s*[:—]?\s*|[:«“\"]\s*)"
    r"([a-z]+(?:['’-][a-z]+)*(?:\s*[,;+]\s*[a-z]+(?:['’-][a-z]+)*)*)"
    r"(?=$|[?!»”\"]|\s+(?:[а-яё]|still|used|today|now|in |currently|common))", re.I)
_YEARS = re.compile(
    r"(?:(?:а|если|теперь|только|по|в|книг\w*|корпус\w*|за|с|дата\w*|издани\w*|"
    r"публикаци\w*|and|what|about|now|only|in|books|published|from|for|between)\s+)*"
    r"(\d{4})\s*(?:[-–—]|по|to|and)\s*(\d{4})(?:\s+(?:год\w*|гг?))?", re.I)
_FREQUENT = re.compile(
    r"\b(?:какое слово (?:чаще всего|самое частое)|самое частое слово|"
    r"(?:the )?most (?:frequent|common) word)\b", re.I)
_SIGNATURE = re.compile(r"\b(?:какие\s+)?слова\s+характерны\s+(?:для|у)\s+", re.I)


def _words(answer: str) -> list[str]:
    """Accept a single, intact word column. Never use titles or free text."""
    lines = answer.splitlines()
    headers = [i for i, line in enumerate(lines)
               if re.match(r"^\s*\|\s*(?:слово|word)\s*\|", line, re.I)]
    if len(headers) != 1:
        return []
    h = headers[0]
    if len(lines) <= h + 2 or not re.match(r"^\s*\|\s*:?-{3,}:?\s*\|", lines[h + 1]):
        return []
    result = []
    for line in lines[h + 2:]:
        if not line.lstrip().startswith("|"):
            break
        word = line.split("|", 2)[1].strip().strip("*").casefold()
        if not _TOKEN.fullmatch(word) or len(word) > 100 or not line.rstrip().endswith("|"):
            return []
        if word not in result:
            result.append(word)
        if len(result) > 50:
            break
    return result


def _clarify(q: str, ru: str, en: str) -> QueryPlan:
    return QueryPlan("clarify", Entities(raw_misc={"raw_text": q}), [], needs_clarify=True,
                     clarify_question=ru if re.search("[а-яё]", q, re.I) else en,
                     authoritative_clarify=True)


def _list_plan(q: str, history: list[dict]) -> QueryPlan | None:
    years = _YEARS.fullmatch(q.strip(" .?!"))
    modern = _MODERN.search(q) and _USAGE.search(q)
    if not (years or modern):
        return None
    last = history[-1] if history and history[-1].get("role") == "assistant" else {}
    explicit = _EXPLICIT.search(q) if modern and not _THESE.search(q) else None
    if explicit:
        words = list(dict.fromkeys(re.split(r"\s*[,;+]\s*", explicit[1].casefold())))
        if words[0] in {"are", "is", "in", "of", "the"} and re.search(r"\bwords\b", q, re.I):
            return None
    elif years or _THESE.search(q):
        words = _words(last.get("content") or "")
        if years and not words:
            return None
    else:
        return None
    if not words or len(words) > 50:
        return _clarify(q, "Уточните список. Пришлите от 1 до 50 английских слов через запятую.",
                        "Please provide a list of 1–50 English words separated by commas.")
    e = Entities(raw_misc={"raw_text": q})
    if years:
        e.year_from, e.year_to = int(years[1]), int(years[2])
        if e.year_from > e.year_to:
            return _clarify(q, "Уточните порядок годов.", "Please check the order of the years.")
        basis = "pub_year" if re.search(r"издани|публикаци|published", q, re.I) else "auto"
        return QueryPlan("word_timeline", e, [PlanStep("word_freq_timelines", {
            "words": words, "bucket_years": 25, "basis": basis,
            "year_from": e.year_from, "year_to": e.year_to,
        })])
    return QueryPlan("word_usage_reference", e, [PlanStep("word_usage_reference", {"words": words})],
                     expected_cost="cheap")


_PREFIX = re.compile(r"^(?:(?:а|нет|теперь|покажи|только|and|now|show|only|the)[ ,]+)*", re.I)
_COUNT = re.compile(r"(?:(?:первые|топ|top|first)[ -]*)?([1-9]\d?)(?:\s+(примера?|примеров|examples?))?", re.I)
_POS = re.compile(r"прилагательные|существительные|глаголы|наречия|adjectives|nouns|verbs|adverbs", re.I)
_BOOK = re.compile(r"(?:во?|in)\s+(?:(?:книге|романе|the book)\s+)?(.+)", re.I)
_WORD = re.compile(rf"(?:слово |word )?({_LEXEME.pattern})(?: в той же книге| in the same book)?")
_READING = re.compile(
    r"(?:(?:для|for) )?[abc][12]|\w+ских(?: авторов)?|[a-z]+ authors|"
    r"(?:без архаизмов|without archaic words)", re.I)


def _change(q: str):
    simple = q.strip(" .?!").casefold()
    tail = _PREFIX.sub("", simple)
    if m := _COUNT.fullmatch(tail):
        return ("examples" if m[2] else "count"), int(m[1])
    if _POS.fullmatch(tail):
        return "pos", extract(q).pos_filter
    if _READING.fullmatch(tail):
        e = extract(q)
        if e.cefr or e.country or e.exclude_archaic:
            return "reading", e
    if m := _BOOK.fullmatch(tail):
        e = extract(q)
        if (e.book_id and not e.multi_book_ids and e.book_title
                and (m[1].strip('«»“”"') == e.book_title.casefold()
                     or KNOWN_BOOKS.get(m[1], (None,))[0] == e.book_id)):
            return "book", e
        if re.fullmatch(r'[«“"][^«»“”"]+[»”"]', m[1]) and not e.book_id:
            return "unknown", None
    if re.fullmatch(r"(?:у|by) [\w -]+", tail):
        e = extract(q)
        if e.author_regex and not e.multi_author_regex:
            return "author", e
    if simple.startswith(("теперь ", "а теперь ", "now ", "слово ", "word ")):
        if (m := _WORD.fullmatch(tail)) and len(m[1]) <= 50 and m[1] not in {"again", "more", "please", "today"}:
            return "word", m[1]
    return None


def _seed(q: str):
    """Only concrete, single-scope operations may receive edits."""
    e = extract(q)
    if e.multi_book_titles or e.multi_book_ids or e.multi_author_regex or e.author_clarify_candidates:
        return None
    if e.book_id and _FREQUENT.search(q):
        return "author_top_words", replace(e, top_n=1)
    if e.author_regex and not e.book_id and _SIGNATURE.search(q):
        return "author_vocab", replace(e, word=None)
    label = classify(q).label
    if (label == "learning_books"
            or label == "top_authors_books" and e.top_n
            or label in ("book_vocab", "author_top_words") and e.book_id
            or label == "author_vocab" and e.author_regex and not e.book_id
            or label == "word_contexts" and e.book_id and e.word and not e.raw_misc.get("usage_example")):
        return label, e
    return None


def _apply(label, e, kind, value):
    if kind == "count" or kind == "examples" and label == "word_contexts":
        return replace(e, top_n=value)
    if kind == "reading" and label == "learning_books":
        return replace(e, country=value.country or e.country, cefr=value.cefr or e.cefr,
                       level=value.level or e.level,
                       exclude_archaic=e.exclude_archaic or value.exclude_archaic)
    if kind == "pos" and value and label in ("author_vocab", "book_vocab", "author_top_words"):
        return replace(e, pos_filter=value)
    if kind == "book" and e.book_id and label in ("book_vocab", "author_top_words", "word_contexts"):
        return replace(e, book_id=value.book_id, book_title=value.book_title,
                       author_regex=None, author_label=None)
    if kind == "author" and e.author_regex and label in ("author_vocab", "top_authors_books", "book_recommendation", "author_top_words"):
        return replace(e, author_regex=value.author_regex, author_label=value.author_label,
                       author_clarify_candidates=value.author_clarify_candidates)
    if kind == "word" and label == "word_contexts":
        return replace(e, word=value)
    return None


def resolve(question: str, history: list[dict] | None) -> QueryPlan | None:
    history = (history or [])[-50:]
    if plan := _list_plan(question, history):
        return plan
    if _FREQUENT.search(question) or _SIGNATURE.search(question):
        seed = _seed(question)
        return build(*seed) if seed else None
    if not history or not (edit := _change(question)):
        return None
    if edit[0] == "unknown":
        return _clarify(question, "Не удалось определить книгу. Уточните название или номер издания PG.",
                        "Please identify the book by title or PG edition ID.")
    edits = [edit]
    for msg in reversed(history):
        if msg.get("role") != "user":
            continue
        q = msg.get("content") or ""
        if is_repeat_request(q):
            continue
        if change := _change(q):
            edits.append(change)
            continue
        if not (seed := _seed(q)):
            if edit[0] == "reading" and edit[1].country:
                return _clarify(question, "Уточните, что подобрать по стране — книги или авторов?",
                                "Which should I filter by country, books or authors?")
            return None
        label, e = seed
        for kind, value in reversed(edits):
            e = _apply(label, e, kind, value)
            if e is None:
                return None
        return build(label, e)
    if len(edits) > 1:
        return _clarify(question, "Уточните исходный запрос. В истории остались только уточнения.",
                        "Please repeat the original request. Only refinements are still visible.")
    return None
