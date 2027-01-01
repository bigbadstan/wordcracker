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
from .author_origin import author_origin
from .entities import KNOWN_BOOKS, Entities, extract, _LEVEL_RE, normalize_cefr
from scripts.v2.patterns.registry import conflicting_book_languages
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
    r"(?:(?:для|for) )?[abc][12]|\w+[сц]ких(?: авторов| писателей)?|[a-z]+ authors|"
    r"именно книги (?:\w+[сц]ких (?:авторов|писателей)|(?:авторов|писателей) из \w+)|"
    r"(?:без архаизмов|without archaic words)", re.I)


_LANGUAGE_EDIT = re.compile(r"(?:на \w+(?: языке)?|in [a-z]+)", re.I)


def _change(q: str):
    simple = normalize_cefr(q).strip(" .?!").casefold()
    tail = _PREFIX.sub("", simple)
    if m := _COUNT.fullmatch(tail):
        return ("examples" if m[2] else "count"), int(m[1])
    if _POS.fullmatch(tail):
        return "pos", extract(q).pos_filter
    if _LANGUAGE_EDIT.fullmatch(tail):
        e = extract(q)
        if e.lang_hint and not e.book_id and not e.author_regex:
            return "language", e.lang_hint
    if _READING.fullmatch(tail):
        e = extract(q)
        if not e.country and (origin := author_origin(tail + " авторов")):
            e = replace(e, country=origin.country)  # «только ирландских»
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
    if (label in ("learning_books", "book_recommendation")
            or label == "top_authors_books" and e.top_n
            or label in ("book_vocab", "author_top_words") and e.book_id
            or label == "author_vocab" and e.author_regex and not e.book_id
            or label == "word_contexts" and e.book_id and e.word and not e.raw_misc.get("usage_example")):
        return label, e
    return None


def _apply(label, e, kind, value):
    if kind == "count" or kind == "examples" and label == "word_contexts":
        return replace(e, top_n=value)
    if kind == "language" and label in _READING_RESULTS:
        return replace(e, lang_hint=value)
    if kind == "reading" and label in _READING_RESULTS:
        return replace(e, country=value.country or e.country, cefr=value.cefr or e.cefr,
                       level=value.level or e.level,
                       exclude_archaic=e.exclude_archaic or value.exclude_archaic)
    if kind == "pos" and value and label in ("author_vocab", "book_vocab", "author_top_words"):
        return replace(e, pos_filter=value)
    if kind == "book" and e.book_id and label in ("book_vocab", "author_top_words", "word_contexts"):
        return replace(e, book_id=value.book_id, book_title=value.book_title,
                       author_regex=None, author_label=None)
    if kind == "author" and (label in {"learning_books", "book_recommendation"} or
                              e.author_regex and label in {"author_vocab", "top_authors_books",
                                                           "author_top_words", "author_closest",
                                                           "author_lookup", "author_metadata"}):
        return replace(e, author_regex=value.author_regex, author_label=value.author_label,
                       author_clarify_candidates=value.author_clarify_candidates)
    if kind == "word" and label == "word_contexts":
        return replace(e, word=value)
    return None


_BOOKS = re.compile(
    r"\b(?:книг[аиуе]?|роман(?:ы|ов)?|рассказ(?:ы|ов)?|произведени[еяй]|"
    r"(?:по|про)?читать|чтения|books?|novels?|stories|read(?:ing)?)\b", re.I)
_SUITABILITY = re.compile(
    r"\b(?:подо?йд[еуё]\w*|подход\w*|осил\w*|справлюсь|по силам|для меня|мне по уровню|"
    r"suitable|suit me|too (?:hard|difficult)|can i manage|my level)\b", re.I)
_FOCUS = re.compile(r"\b(?:его|е[её]|него|не[её]|этого автора|у автора|этой писательницы|"
                    r"у него|у не[её]|от него|от не[её]|his|her|him|that author|this author)\b", re.I)
_OTHER_TOPIC = re.compile(
    r"\b(?:слов\w*|лексик\w*|цитат\w*|перев\w*|выгруз\w*|частот\w*|этимолог\w*|"
    r"word\w*|vocabulary|translate|quotes?|frequency|collocat\w*|isbn|pg\d+)\b", re.I)
_RESET = re.compile(
    r"\b(?:вообще|в целом|по всему корпусу|любых авторов|без привязки|без ограничения по автору|"
    r"других (?:авторов|писателей)|any author|in general|across the corpus)\b", re.I)
_PLURAL_AUTHOR = re.compile(r"\b(?:из них|этих авторов|этих писателей|у них|их книги|"
                            r"of them|their books|(?:these|those) authors)\b", re.I)
_READING_RESULTS = {"learning_books", "book_recommendation"}


_EXCLUSION = re.compile(
    r"(?i:\b(?:не (?:у |его\b|е[её]\b)|кроме |исключая |except |other than |not by ))"
    r"|(?i:\bне )(?=[A-ZА-ЯЁ])")
# Signals of a new subject the catalogue parser may not recognise. Never
# silently substitute the last author for a different name.
_UNRESOLVED_NAME = re.compile(
    r"(?i:\b(?:books? by|novels? by|written by|книг[аиуе]? у|почитать у) )"
    r"(?!(?i:него|не[её]|них|этого|этой|him|her|them|this|that)\b)\w+"
    r"|(?i:\b(?:книг[аиуе]?|романы|рассказы|читать|у|by) )(?!(?:[ABC][12]|CEFR)\b)[А-ЯЁA-Z][а-яёa-z]+"
    r"|(?i:\b\w+['’]s books\b)")
_SIGNATURE_FOCUS = re.compile(
    r"\b(?:(?:фирменн|характерн|типичн|любим)\w* (?:слов|лексик)\w*|словарь|лексик[ау]|"
    r"слова (?:у (?:него|не[её]) )?характерны|signature words|distinctive words|vocabulary)\b", re.I)


_ORDINAL = re.compile(
    r"\b(?:(перв|втор|трет|четв[её]рт|пят)(?:ого|ьего|ый|ий|ому|ьему|ая|ей|ой)"
    r"(?! (?:книг|роман|рассказ|глав|издани))|"
    r"(first|second|third|fourth|fifth) (?:author|writer|one))\b"
    r"|(?:№|#|(?:автор[ау]?|номер|number|author)\s+)\s*(\d{1,3})\b"
    r"|\b(\d{1,3})-?(?:го|й|ому) (?:автор|писател)", re.I)
_RANK = {"перв": 1, "втор": 2, "трет": 3, "четверт": 4, "пят": 5,
         "first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5}


def _ranked_reading(q, e, prev):
    """Interpret a position in the selected snapshot, not in the latest text."""
    from .research import _literal_selector
    matches = list(_ORDINAL.finditer(q))
    if not matches:
        return None
    m = matches[0]
    rank = int(m[3] or m[4]) if m[3] or m[4] else _RANK[(m[1] or m[2]).lower().replace("ё", "е")]
    names = prev.raw_misc.get("neighbors", [])
    if (len(matches) != 1 or not 1 <= rank <= len(names) or e.author_regex or e.multi_author_regex
            or _RESET.search(q) or _EXCLUSION.search(q)):
        return _clarify(q, "Уточните одного автора из таблицы по имени или номеру строки.",
                        "Please select one author by name or row number in the table.")
    e = replace(e, author_label=None, author_regex=_literal_selector(names[rank - 1]) + "$",
                top_n=None, author_clarify_candidates=[])
    return build("learning_books" if e.cefr or e.level else "book_recommendation", e)


def author_transition(question, scope):
    """A focused author can lead to a different analysis in this branch."""
    if not scope or not scope[1].author_regex or scope[1].book_id:
        return None
    if not (_FOCUS.search(question) and _SIGNATURE_FOCUS.search(question)):
        return None
    e = extract(question)
    if (e.author_regex or e.book_id or e.book_title or e.cefr or _EXCLUSION.search(question)
            or _RESET.search(question) or _UNRESOLVED_NAME.search(question)):
        return None
    return build("author_vocab", replace(e, author_regex=scope[1].author_regex,
                                         author_label=scope[1].author_label, word=None))


def reading_transition(question: str, scope=None, *, transcript=None):
    """Switch task while carrying only applicable subject/reading filters.

    Book counts from a style ranking, POS filters and previous time ranges
    are not reading constraints. A new explicit author replaces the focus.
    The returned flag controls lineage, including a deliberate topic reset.
    """
    q = " ".join(normalize_cefr(question).strip(" .?!").split())
    books, level = _BOOKS.search(q), _LEVEL_RE.search(q)
    related = _FOCUS.search(q) or _SUITABILITY.search(q) or _PLURAL_AUTHOR.search(q)
    if not (books or level or related) or _OTHER_TOPIC.search(q) or conflicting_book_languages(q):
        return None
    if scope is None and transcript and len(transcript) >= 2:
        user, reply = transcript[-2:]
        if user.get("role") == "user" and reply.get("role") == "assistant":
            from .research import recover_style_scope, _read_scope
            scope = _read_scope(recover_style_scope(user.get("content", "")))
    label, prev = scope or (None, None)
    reading = label in _READING_RESULTS
    focused = bool(prev and prev.author_regex and not prev.book_id)
    if not (level and (books or related) or focused and (books or level or related)):
        return None
    ranked = label == "author_closest" and _ORDINAL.search(q)
    if (not level and not related and not ranked and not re.fullmatch(
            r"(?:(?:и|а|теперь|посоветуй|покажи|какие|что|and|which|what|show|me) )*"
            r"(?:книги|романы|рассказы|почитать|читать|books|novels|to read)", q, re.I)):
        return None
    if not books and not related and not ranked and not re.fullmatch(
            r"(?:(?:а|теперь|если|для|только|у меня|на|уровень|уровня|и|now|for|what about|at) )*"
            r"[abc][12]", q, re.I):
        return None
    e = extract(question)
    if (e.book_id or e.book_title or e.multi_book_titles or e.multi_author_regex or
            e.year_from or e.year_to or e.word and not books):
        return None
    if e.country and e.cefr and re.search(r"\b\w+ (?:авторов|писателей|authors?|writers?)\b", q, re.I):
        # Nationality alone is not an instruction to change text language.
        from scripts.v2.patterns.registry import BOOK_LANGUAGE_RE, EXPLICIT_TEXT_LANGUAGE_RE
        if not (BOOK_LANGUAGE_RE.search(q) or EXPLICIT_TEXT_LANGUAGE_RE.search(q)):
            e = replace(e, lang_hint=None)
    if ranked:
        return _ranked_reading(q, e, prev), True
    if re.search(r"\b(?:книг[аиуе]?|читать|почитать|books?|read)\s+(?:про|об?|about|on)\s+", q, re.I):
        # A topic constraint cannot be applied by the popularity tool.
        return None
    if (_EXCLUSION.search(q) or not e.author_regex and not e.country and _UNRESOLVED_NAME.search(q)):
        return _clarify(q, "Уточните полное имя автора, чьи книги нужно подобрать.",
                        "Please give the full name of the author to include."), False
    if label == "author_closest" and _PLURAL_AUTHOR.search(q) and not e.author_regex:
        return _clarify(q, "Уточните, чьи книги проверить. Назовите автора или номер строки в таблице.",
                        "Which author's books should I check? Name an author in the table."), True
    # A new broad request explicitly filtered by country or language
    # must not inherit an unrelated author's name.
    inherit = bool((focused or reading) and not _RESET.search(q)
                   and (_FOCUS.search(q) or not e.country and not e.lang_hint))
    if e.author_regex:
        if (focused and inherit and e.author_regex.endswith(",") and
                prev.author_regex.startswith(e.author_regex)):
            e = replace(e, author_regex=prev.author_regex, author_label=prev.author_label,
                        author_clarify_candidates=[])
        elif not reading:
            inherit = False
    elif inherit and focused:
        e = replace(e, author_regex=prev.author_regex, author_label=prev.author_label)
    elif _FOCUS.search(q) and not focused:
        return _clarify(q, "Уточните, какого автора вы имеете в виду.", "Which author do you mean?"), False
    if inherit and reading:
        e = replace(e, country=e.country or prev.country, lang_hint=e.lang_hint or prev.lang_hint,
                    cefr=e.cefr or prev.cefr, level=e.level or prev.level,
                    exclude_archaic=e.exclude_archaic or prev.exclude_archaic,
                    top_n=e.top_n or prev.top_n)
    if not e.cefr and not books and not e.level:
        return _clarify(q, "С каким уровнем чтения сравнить книги? Например, B1 или B2.",
                        "Which reading level should I check, for example B1 or B2?"), inherit
    return build("learning_books" if e.cefr or e.level else "book_recommendation", e), inherit


def resolve(question: str, history: list[dict] | None, *, reading_checked=False) -> QueryPlan | None:
    history = (history or [])[-50:]
    if not reading_checked and (target := reading_transition(question, transcript=history)):
        return target[0]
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
