"""Resolve a reference to a displayed edition or a numbered, offered operation."""
from __future__ import annotations

import re
from .builders._common import PlanStep, QueryPlan
from .dialogue_choices import choice_index, extract_offers, legacy_book_id
from .entities import Entities, _find_book
from .followups import _clarify
from .plan import build

CHOICES = frozenset(("about", "examples", "author_books", "vocabulary", "readability",
                     "translate", "level", "usage", "editions"))
_PG = re.compile(r"PG[1-9][0-9]{0,8}")
_ABOUT = re.compile(
    r"\b(?:о ч[её]м|про что|в ч[её]м сюжет|краткое содержание|аннотаци[юя]|"
    r"кратко (?:перескажи|расскажи)|расскажи (?:мне )?сюжет|какой (?:у не[её] )?сюжет|"
    r"what(?:'s| is) .{1,200}? about|what is it about|plot summary|summari[sz]e|synopsis)\b", re.I)
_PREFIX = re.compile(r"^(?:(?:а|и|теперь|скажи|пожалуйста|ну|мне|расскажи|кратко|"
                     r"это|эта|этот|в|книге|книги|книга|роман|романе|повесть|рассказ|"
                     r"the book|the novel|give me|please|of|about|summary)\s+)+", re.I)
_REFERENTS = {"", "а", "и", "теперь", "а теперь", "она", "он", "она вообще", "эта книга", "эта книжка", "этот рассказ", "книга",
              "эта история", "этот роман", "там", "it", "the book", "this book", "this one"}
_QUOTES = ' \t\r\n«»"“”‘’.,!?—:;-'
_DIRECT = {
    "examples": r"(?:(?:покажи|дай|найди|приведи) )?(?:мне )?примеры(?: употребления)?(?: слов)?"
                r"(?: из (?:этой )?(?:книги|не[её]|текста))?|(?:show )?(?:word )?examples(?: from (?:it|the book))?",
    "author_books": r"(?:что ещ[её] (?:у него|почитать)|другие книги(?: (?:этого )?автора)?|"
                    r"(?:show )?other books(?: by (?:this|the) author)?)",
    "vocabulary": r"(?:покажи )?(?:характерные|фирменные|типичные) слова(?: (?:из |в )?(?:этой )?книг[ие])?|"
                  r"(?:show )?signature words",
    "editions": r"(?:покажи |найди )?другие издания(?: этой книги)?|(?:show )?other editions",
    "readability": r"(?:какой )?(?:у не[её] )?уровень(?: чтения)?|насколько сложно читать|"
                   r"(?:what is (?:its|the) )?reading level|cefr|readability",
}


def _clean(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def _title_match(requested, title):
    a, b = _clean(requested), _clean(title)
    return bool(a and b) and (a == b or a == _clean(re.split(r"[:;]", title)[0]))


def one_edition(data):
    """Never use an arbitrary first search hit for an ambiguous title."""
    if not isinstance(data, dict):
        return None
    rows = data.get("matches")
    if not isinstance(rows, list) or not rows or not all(isinstance(r, dict) for r in rows):
        return None
    if len(rows) > 1:
        q = data.get("title_query", "")
        rows = [r for r in rows if isinstance(q, str) and isinstance(r.get("title"), str)
                and _title_match(q, r["title"])]
    if len(rows) != 1:
        return None
    pg = rows[0].get("id")
    return rows[0] if isinstance(pg, str) and _PG.fullmatch(pg) else None


def book_scope(plan, results):
    if plan.intent not in {"book_about", "book_examples", "book_editions", "book_lookup", "book_readability"}:
        return {}
    for r in reversed(results):
        if not r.ok or not isinstance(r.data, dict) or (r.source_info and r.source_info.has_user_uploads):
            continue
        if r.tool == "find_book" and plan.intent == "book_lookup":
            row = one_edition(r.data)
            if not row:
                continue
            pg, title = row["id"], row.get("title")
        elif r.tool in ("book_opening", "other_editions", "book_readability"):
            pg, title = r.data.get("pg_id") or r.data.get("id"), r.data.get("title")
            if pg != r.query.get("pg_id"):
                continue
        else:
            continue
        if not isinstance(pg, str) or not _PG.fullmatch(pg):
            continue
        if plan.entities.book_id and pg != plan.entities.book_id:
            continue
        result = {"intent": "book_lookup", "book_id": pg}
        if isinstance(title, str) and title.strip() and not re.search(r"[\x00-\x1f<>]", title):
            result["book_title"] = title.strip()[:200]
        if plan.entities.cefr:
            result["cefr"] = plan.entities.cefr
        return result
    return {}


def _opening(pg=None, *, title=None, examples=False, level=None, editions=False):
    steps = []
    args = {"examples": True} if examples else {}
    if pg:
        args["pg_id"] = pg
    else:
        literal = re.escape(title).replace(r"\ ", " ")
        steps.append(PlanStep("find_book", {"title": literal, "top": 5, "lang": "en"}))
    tool = "other_editions" if editions else "book_opening"
    steps.append(PlanStep(tool, args, depends_on=[] if pg else [0],
                          inject_result_as=None if pg else "unique_book", optional=not pg))
    intent = "book_editions" if editions else "book_examples" if examples else "book_about"
    return QueryPlan(intent,
                     Entities(book_id=pg, book_title=title, cefr=level), steps)


def _target(question):
    q = " ".join(question.strip(_QUOTES).split())
    if not _ABOUT.search(q):
        return None
    if re.search(r"\b(?:слова?|выражение|идиома|говорит (?:автор|герой)|эта фраза|статья|речь|мы говорили|наш диалог|наш разговор|"
                 r"эти книги|обе книги|они|какие книги|these books|this phrase|this word|we talking|our conversation|this chat)\b", q, re.I):
        return None
    en = re.fullmatch(r"(?:what's|what is) (.+) about", q, re.I)
    text = en[1] if en else _ABOUT.sub(" ", q, count=1)
    text = " ".join(text.strip(_QUOTES).split())
    text = re.sub(r"\s+(?:без спойлеров|кратко|пожалуйста|please|without spoilers)$", "", text, flags=re.I)
    if re.sub(r"^(?:а|и|теперь|а теперь) ", "", text.casefold()) in _REFERENTS:
        return ""
    text = re.sub(r"\s+(?:эта книга|книга|этот роман|этот рассказ|она|он)$", "", text, flags=re.I)
    text = _PREFIX.sub("", text.strip(_QUOTES)).strip(_QUOTES)
    return "" if text.casefold() in _REFERENTS else text


def _missing(q):
    return _clarify(q, "Укажите название книги или номер издания PG.",
                    "Please give the book title or Project Gutenberg edition ID.")


def _action(q, operation, pg, level):
    if not pg:
        return _missing(q)
    if operation == "editions":
        return _opening(pg, editions=True, level=level)
    if operation in ("examples", "about"):
        return _opening(pg, examples=operation == "examples", level=level)
    if operation in ("vocabulary", "readability"):
        return build("book_vocab" if operation == "vocabulary" else "book_readability", Entities(book_id=pg))
    if operation == "author_books":
        from scripts.v2.book_text import book_meta
        from .research import _literal_selector, _rank_name
        meta = book_meta(pg)
        author = (meta or {}).get("author")
        if not _rank_name(author):
            return _missing(q)
        plan = build("learning_books", Entities(author_regex=_literal_selector(author) + "$",
                                               lang_hint="en", cefr=level, top_n=5))
        plan.steps[0].args["exclude_pg_ids"] = [pg]
        return plan
    return None


def _list_match(target, books):
    from scripts.v2.book_text import book_meta
    choices = [b for b in books if _title_match(target, b["title"]) or target.upper() == b["id"]]
    if len(choices) != 1:
        return None
    entry = choices[0]
    meta = book_meta(entry["id"])
    if (meta and meta["author"] == entry["author"]
            and (_title_match(entry["title"], meta["title"]) or meta["title"][:120] == entry["title"])):
        return entry["id"]
    return None


def book_question(q, source):
    """Return a plan and whether it actually used the selected result."""
    scope = source.get("scope", {})
    pg = scope.get("book_id")
    level = scope.get("cefr")
    if pg:
        short = re.sub(r"^(?:а|и|теперь|and|now) ", "", q.casefold().strip(_QUOTES))
        for op, pattern in _DIRECT.items():
            if re.fullmatch(pattern, short) and (op != "examples" or not source.get("words")):
                return _action(q, op, pg, level), True

    target = _target(q)
    if target is None:
        return None, False
    if not target:
        if pg:
            return _opening(pg, level=level), True
        books = source.get("books") or []
        if len(books) == 1:
            edition = _list_match(books[0]["id"], books)
            if edition:
                return _opening(edition, level=level), True
        return _missing(q), False
    if len(target) > 200 or re.search(r"[<>]|(?:\bPG\d+\b.*\bPG\d+\b)", target, re.I):
        return _missing(q), False
    if source.get("books"):
        chosen = _list_match(target, source["books"])
        if chosen:
            return _opening(chosen, level=level), True
    if pg and (target.upper() == pg or _title_match(target, scope.get("book_title", ""))):
        return _opening(pg, level=level), True

    # A new explicit title starts its own branch. Never guess by row position.
    if _PG.fullmatch(target.upper()):
        return _opening(target.upper()), False
    from scripts.v2.book_resolver import resolve_ru_book_alias
    alias = resolve_ru_book_alias(target.casefold())
    edition, title = alias[:2] if alias else _find_book(target)
    if edition and _PG.fullmatch(edition) and (alias or title and _title_match(target, title)):
        return _opening(edition, title=title), False
    return _opening(title=target), False


def resolve_choice(question, source, words):
    """A number selects an operation on this card, never an arbitrary tool."""
    scope = source.get("scope", {})
    index = choice_index(question)
    if index is None:
        return None, None
    tail = source.get("previous_answer", "")
    offers = scope.get("offers") or extract_offers(tail)
    if not offers:
        return None, None
    if not 1 <= index <= len(offers):
        n = len(offers)
        return _clarify(question, f"Выберите номер варианта от 1 до {n}.",
                        f"Choose an option from 1 to {n}."), None
    operation = offers[index - 1]
    pg = scope.get("book_id")
    if not pg and not scope and tail:
        pg = legacy_book_id(tail)
        # Old answers sometimes omitted the PG column. Recover only the
        # original title of this exact card, never a title from model prose.
        if not pg and operation in {"examples", "about", "editions"}:
            target = _target(source.get("previous_question", ""))
            if target and len(target) <= 200:
                return _opening(title=target, examples=operation == "examples",
                                editions=operation == "editions"), None
    if operation in {"translate", "level", "usage"} or operation == "examples" and words and not pg:
        return None, operation
    if operation in ("author_books", "vocabulary") and not pg and scope:
        from .research import _read_scope
        restored = _read_scope(scope)
        if restored and restored[1].author_regex:
            prev = restored[1]
            entity = Entities(author_regex=prev.author_regex, author_label=prev.author_label,
                              cefr=prev.cefr if operation == "author_books" else None)
            return build("learning_books" if operation == "author_books" else "author_vocab", entity), None
    return _action(question, operation, pg, scope.get("cefr")), None


def transcript_choice(q, transcript):
    if len(transcript) < 2 or choice_index(q) is None:
        return None
    u, a = transcript[-2:]
    if (u.get("role") != "user" or a.get("role") != "assistant" or a.get("partial")
            or not isinstance(a.get("content"), str) or not isinstance(u.get("content"), str)):
        return None
    tail = a["content"][-1600:]
    # Typed replies use a compact heading. Older clients supplied a table.
    pg = re.search(r"^### [^\n]{1,220} · (PG[1-9][0-9]{0,8})\s*$", tail, re.M)
    return resolve_choice(q, {"scope": {"book_id": pg[1]} if pg else {},
                              "previous_question": u["content"][:512], "previous_answer": tail}, [])[0]
