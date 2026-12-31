"""Versioned, stateless dialogue protocol. Both HTTP clients keep the notebook.

One turn reads ONE immutable source plus a selection. An id establishes lineage,
never authority to access a server object. We accept bounded user filters only.
No executable step, regex, answer text, computed figure or client's assertion of
frequency is trusted. Saved results are produced from live ToolResults.
"""
from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass, field

from scripts.v2.table_extract import extract_tables
from scripts.v2.lexeme import WORD as _TOKEN
from scripts.v2.word_list_evidence import word_table
from . import history
from . import followups as edits
from .builders._common import PlanStep, QueryPlan
from .entities import AUTHOR_ALIASES, Entities
from .plan import build

_AUTHOR_SOURCES = {"author_closest", "author_lookup", "author_metadata"}
_EDITABLE = _AUTHOR_SOURCES | {"author_vocab", "author_top_words", "book_vocab", "word_contexts",
             "learning_books", "top_authors_books", "book_recommendation"}
_STRING_FIELDS = {
    "book_id": r"PG[1-9][0-9]{0,8}",
    "book_title": r"[^\x00-\x1f<>]{1,200}",
    "word": _TOKEN.pattern,
    "country": r"[A-Z]{2}",
    "cefr": r"[ABC][12]",
    "lang_hint": r"[a-z]{2,3}",
    "level": r"basic|intermediate|advanced|rare",
    "top_metric": r"books|downloads|tokens",
}
_PARAM_KEYS = {"usage": set(), "common": set(), "level": set(), "translate": set(),
               "period": {"year_from", "year_to", "basis"},
               "compare": {"author", "author2"}, "examples": {"author", "pg_id"}}


def _require(condition):
    if not condition:
        raise ValueError("Invalid research context")


def _word_list(values: list) -> list[str]:
    _require(isinstance(values, list) and len(values) <= 200)
    _require(all(isinstance(w, str) and len(w) <= 100 and w == w.lower() and _TOKEN.fullmatch(w) for w in values))
    _require(len(set(values)) == len(values))
    return values


def _rank_name(name):
    # Literal catalogue labels, never expressions or computed distances.
    return (isinstance(name, str) and 1 <= len(name) <= 100
            and re.fullmatch(r"[\wÀ-ÿ .(),’'-]+", name) and any(c.isalpha() for c in name))


def _read_scope(scope: dict) -> tuple[str, Entities] | None:
    """Restore only declarative filters, never use client-supplied tool args."""
    _require(isinstance(scope, dict))
    if not scope:
        return None
    fields = dict(scope)
    label = fields.pop("intent", "")
    if "offers" in fields:
        from .book_dialogue import CHOICES
        offers = fields.pop("offers")
        _require(isinstance(offers, list) and 1 <= len(offers) <= 8 and
                 all(isinstance(x, str) and x in CHOICES for x in offers))
    if label == "book_lookup":
        _require(set(fields) <= {"book_id", "book_title", "cefr"} and "book_id" in fields)
        for key, value in fields.items():
            _require(isinstance(value, str) and re.fullmatch(_STRING_FIELDS[key], value))
        return None
    if label == "author_compare":
        # A comparison is an ordered subject in its own right. It must never
        # enter the generic single-author path with a missing author filter.
        names = fields.get("authors")
        _require(isinstance(names, list) and len(names) == 2 and all(_rank_name(n) and n.strip() == n for n in names)
                 and names[0].casefold() != names[1].casefold())
        _require(set(fields) <= {"authors", "top_n", "cefr", "reading", "pos_filter"})
        if "reading" in fields:
            _require(fields["reading"] is True and "pos_filter" not in fields)
        if "cefr" in fields:
            _require(fields.get("reading") and isinstance(fields["cefr"], str)
                     and re.fullmatch(_STRING_FIELDS["cefr"], fields["cefr"]))
        if "top_n" in fields:
            _require(type(fields["top_n"]) is int and 1 <= fields["top_n"] <= (3 if fields.get("reading") else 200))
        if "pos_filter" in fields:
            tags = fields["pos_filter"]
            _require(isinstance(tags, list) and 1 <= len(tags) <= 8 and all(
                isinstance(t, str) and re.fullmatch(r"[A-Z]{2,8}", t) for t in tags))
        return None
    _require(isinstance(label, str) and label in _EDITABLE | {"word_timeline"})
    entity = Entities()
    if "neighbors" in fields:
        names = fields.pop("neighbors")
        _require(label == "author_closest" and isinstance(names, list) and 1 <= len(names) <= 30
                 and all(_rank_name(n) for n in names) and len(names) == len(set(names)))
        entity.raw_misc["neighbors"] = names
    name = fields.pop("author_name", None)
    if name is not None:
        _require(_rank_name(name))
        # A ranked neighbour need not have an alias in the curated lexicon.
        # Without an alias only a full, anchored literal match is permitted.
        if "author_label" not in fields:
            _require(label in ("learning_books", "book_recommendation", "author_vocab")
                     and "book_id" not in fields)
            entity.author_regex = _literal_selector(name) + "$"
    for k, v in fields.items():
        if k in _STRING_FIELDS:
            _require(isinstance(v, str) and len(v) <= 200 and re.fullmatch(_STRING_FIELDS[k], v))
        elif k == "author_label":
            _require(isinstance(v, str) and v in AUTHOR_ALIASES)
            entity.author_regex = AUTHOR_ALIASES[v]
            if name:
                # When the resolver narrowed a surname, keep the exact
                # literal prefix. Never accept a regex supplied on the wire.
                _require(entity.author_regex.endswith(",") and
                         name.startswith(entity.author_regex.removeprefix("^") + " "))
                entity.author_regex = _literal_selector(name)
        elif k == "pos_filter":
            _require(isinstance(v, list) and 1 <= len(v) <= 8 and all(
                isinstance(tag, str) and re.fullmatch(r"[A-Z]{2,8}", tag) for tag in v))
        elif k in ("year_from", "year_to"):
            _require(type(v) is int and 1000 <= v <= 2099)
        elif k == "top_n":
            _require(type(v) is int and 1 <= v <= 200)
        elif k == "exclude_archaic":
            _require(type(v) is bool)
        elif k == "strict_names":
            _require(type(v) is bool)
            entity.raw_misc["_propn_strict"] = v
            continue
        elif k == "ngram":
            _require(type(v) is int and 1 <= v <= 3)
            entity.raw_misc["raw_text"] = ("", "", "bigram", "trigram")[v]
            continue
        else:
            raise ValueError("Unknown research filter")
        setattr(entity, k, v)
    _require(label not in _AUTHOR_SOURCES or bool(entity.author_regex and not entity.book_id))
    _require(not entity.book_title or entity.book_id)
    if label == "word_timeline":
        return None
    return label, entity


def _literal_selector(name: str) -> str:
    # Parentheses and periods occur in canonical catalogue names. The
    # client may send a literal name, never a regular expression.
    return "^" + re.sub(r"([().])", r"\\\1", name)


def _pivot_scope(e, author: str) -> dict:
    """Bind the principal author returned by the tool, never a neighbour."""
    alias = AUTHOR_ALIASES.get(e.author_label)
    if (not alias or not isinstance(author, str) or not e.author_regex or
            not re.fullmatch(r"[\wÀ-ÿ .(),’'-]{1,100}", author)):
        return {}
    if alias.endswith(","):
        if not author.startswith(alias.removeprefix("^") + " "):
            return {}
        if e.author_regex not in (alias, "^" + author) and not re.search(e.author_regex, author, re.I):
            return {}
        scope = {"intent": "author_closest", "author_label": e.author_label, "author_name": author}
    elif re.search(alias, author, re.I):
        scope = {"intent": "author_closest", "author_label": e.author_label}
    else:
        return {}
    _read_scope(scope)
    return scope


def recover_style_scope(question: str) -> dict:
    """Recover a pre-3.0.1 pivot using the same local corpus selector.

    Legacy saved tables contain only neighbours. Re-resolve the question
    belonging to the selected record, without inspecting answer Markdown.
    """
    if not isinstance(question, str) or not 1 <= len(question) <= 512:
        return {}
    from .intent import classify
    if classify(question).label != "author_closest":
        return {}
    e = edits.extract(question)
    if (not e.author_regex or e.author_label not in AUTHOR_ALIASES or e.multi_author_regex
            or e.book_id or e.multi_book_titles):
        return {}
    from scripts.rag_tools import _burrows_load, _burrows_pivot
    from .builders.author import _burrows_selector
    try:
        cache = _burrows_load()
        pivot = _burrows_pivot(cache, _burrows_selector(e.author_regex)) if cache is not None else None
        return _pivot_scope(e, pivot[1]) if pivot else {}
    except (ImportError, OSError, ValueError, KeyError, TypeError, re.error):
        return {}


def _selector_text(selector):
    return re.sub(r"\\([ ().'-])", r"\1", selector.removeprefix("^").removesuffix("$"))


def canonical_pair(e: Entities) -> list[str] | None:
    """Resolve two selectors without interpreting a generated answer or guessing namesakes."""
    if (not e.author_regex or len(e.multi_author_regex) != 1 or e.book_id or e.book_title
            or e.multi_book_ids or e.multi_book_titles or e.author_clarify_candidates):
        return None
    from scripts.v2.entity_resolver_v6.prominence import get_prominence_index
    index = get_prominence_index().get("by_canonical", {})
    names = []
    for rx in (e.author_regex, *e.multi_author_regex):
        prefix = _selector_text(rx)
        if not _rank_name(prefix):
            return None
        if prefix in index or rx.endswith("$"):
            names.append(prefix)
        else:
            matched = [n for n in index if n.startswith(prefix)]
            if len(matched) != 1 or not _rank_name(matched[0]):
                return None
            names.append(matched[0])
    return names if names[0].casefold() != names[1].casefold() else None


def _comparison_scope(e, results=()):
    if len(e.multi_author_regex) != 1 or not e.author_regex or e.book_id or e.book_title:
        return {}
    names = []
    probes = [r for r in results if r.tool == "author_metadata"]
    if probes:
        if len(probes) != 2:
            return {}
        for r, rx in zip(probes, (e.author_regex, *e.multi_author_regex)):
            matched = r.data.get("authors_matched") if r.ok and isinstance(r.data, dict) else None
            if (not isinstance(matched, list) or len(matched) != 1 or not _rank_name(matched[0])
                    or r.query.get("author_regex") != rx or not matched[0].startswith(_selector_text(rx))):
                return {}
            names.append(matched[0])
    else:
        names = canonical_pair(e)
    if not names or names[0].casefold() == names[1].casefold():
        return {}
    scope = {"intent": "author_compare", "authors": names}
    if e.pos_filter:
        scope["pos_filter"] = list(e.pos_filter)
    if e.top_n and 1 <= e.top_n <= 200:
        scope["top_n"] = e.top_n
    return scope


def recover_comparison_scope(question: str) -> dict:
    """Use only the selected pre-3.0.4 question. No global transcript scan."""
    if not isinstance(question, str) or not 1 <= len(question) <= 512:
        return {}
    from .intent import classify
    if classify(question).label != "author_compare":
        return {}
    return _comparison_scope(edits.extract(question))


def _scope(plan: QueryPlan, results=()) -> dict:
    label = "author_top_words" if plan.intent == "book_top_words" else plan.intent
    e = plan.entities
    if label in {"book_about", "book_examples", "book_editions", "book_lookup", "book_readability"}:
        from .book_dialogue import book_scope
        return book_scope(plan, results)
    if label == "learning":
        # The list stays tied to its edition, so examples and further
        # questions use the same text.
        if not e.book_id or not re.fullmatch(_STRING_FIELDS["book_id"], e.book_id):
            return {}
        scope = {"intent": "book_lookup", "book_id": e.book_id}
        if e.book_title and re.fullmatch(_STRING_FIELDS["book_title"], e.book_title):
            scope["book_title"] = e.book_title
        if e.cefr:
            scope["cefr"] = e.cefr
        return scope
    if label == "book_readability_compare" and e.raw_misc.get("author_pair"):
        pair = {"intent": "author_compare", "authors": list(e.raw_misc["author_pair"]), "reading": True}
        if e.cefr:
            pair["cefr"] = e.cefr
        if e.top_n:
            pair["top_n"] = e.top_n
        return pair
    if label in {"author_compare", "author_vocab"} and e.multi_author_regex:
        return _comparison_scope(e, results)
    if label == "author_closest":
        if e.multi_author_regex or len(results) != 1:
            return {}
        r = results[0]
        if not r.ok or r.tool != "author_influences" or not isinstance(r.data, dict):
            return {}
        scope = _pivot_scope(e, r.data.get("pivot_author"))
        rows = r.data.get("top")
        if scope and isinstance(rows, list) and rows:
            names = [r.get("author") if isinstance(r, dict) else None for r in rows[:30]]
            if (all(_rank_name(n) for n in names) and len(names) == len(set(names))
                    and len(json.dumps(names, ensure_ascii=False).encode()) <= 6500):
                scope["neighbors"] = names
        return scope
    if (label not in _EDITABLE | {"word_timeline"} or e.multi_author_regex or
            e.multi_book_ids or e.multi_book_titles or e.author_clarify_candidates):
        return {}
    if label == "word_contexts" and (not e.book_id or not e.word or e.raw_misc.get("usage_example")):
        return {}
    if label == "author_vocab" and not e.author_regex or label == "book_vocab" and not e.book_id:
        return {}
    scope = {"intent": label}
    if e.author_regex and not e.book_id:
        if not e.author_label and e.author_regex.endswith("$"):
            name = re.sub(r"\\([ ().'-])", r"\1", e.author_regex[1:-1])
            if not _rank_name(name) or _literal_selector(name) + "$" != e.author_regex:
                return {}
            scope["author_name"] = name
        elif AUTHOR_ALIASES.get(e.author_label) != e.author_regex:
            scope["author_name"] = re.sub(r"\\([ ().'-])", r"\1", e.author_regex.removeprefix("^"))
        if e.author_label:
            scope["author_label"] = e.author_label
    for k in (*_STRING_FIELDS, "pos_filter", "top_n", "year_from", "year_to", "exclude_archaic"):
        if k == "word" and label != "word_contexts":
            continue
        if v := getattr(e, k):
            scope[k] = v
    if e.raw_misc.get("_propn_strict"):
        scope["strict_names"] = True
    if label == "author_top_words" and plan.steps:
        scope["ngram"] = plan.steps[-1].args.get("n", 1)
    try:
        _read_scope(scope)
    except ValueError:
        return {}
    return scope


def _reader_lists(values):
    """Only deliberate user marks may be persisted. Never accept computed scores."""
    known = _word_list(values["known"])
    read = values["read"]
    _require(isinstance(read, list) and len(read) <= 100 and
             all(isinstance(pg, str) and re.fullmatch(r"PG[1-9][0-9]{0,8}", pg) for pg in read)
             and len(set(read)) == len(read))
    return known, read


def validate_reader_settings(value):
    _require(isinstance(value, dict) and set(value) == {"enabled", "level", "read", "known"})
    _require(type(value["enabled"]) is bool)
    _require(isinstance(value["level"], str) and re.fullmatch(r"(?:[ABC][12])?", value["level"]))
    _reader_lists(value)


def _reader_params(params):
    _require(isinstance(params, dict))
    if set(params) == {"reason"}:
        _require(params["reason"] in ("disabled", "level"))
        return params
    required = {"cefr", "known", "read", "focus"}
    _require(required <= set(params) <= required | {"author_name", "author_label", "followup"})
    _require("followup" not in params or params["followup"] is True)
    known, _ = _reader_lists(params)
    focus = _word_list(params["focus"])
    # The scorer folds typographic apostrophes and case. Match that
    # boundary so a word can never count towards both categories.
    _require(len(focus) <= 30 and len({w.casefold().replace("’", "'") for w in known + focus})
             == len(known) + len(focus))
    _reader_entity(params)
    return params


def _reader_entity(params):
    # Reuse the same literal author selectors and CEFR whitelist as all
    # notebook edits. No arbitrary fields, tool parameters or regexes.
    filters = {k: v for k, v in params.items() if k in {"cefr", "author_name", "author_label"}}
    _, e = _read_scope({"intent": "learning_books", "lang_hint": "en", **filters})
    e.raw_misc["reader"] = {k: params[k] for k in ("read", "known", "focus")}
    return e


def _reader_edit(question, source, params):
    """Apply only a narrow reading edit to the selected card.

    Author, level and display limits belong to this branch. Private marks
    come from the current request, never from a historical snapshot.
    """
    _, e = _read_scope(source["scope"])
    e.lang_hint = "en"
    e.raw_misc["reader"] = {k: params[k] for k in ("read", "known", "focus")}
    text = " ".join(edits.normalize_cefr(question).strip(" .?!").split())
    tail = edits._PREFIX.sub("", text)
    count = re.fullmatch(r"(?:(?:первые|топ|top|first)[ -]*)?([1-9][0-9]?)(?: (?:книг[аиу]?|books?))?",
                         tail, re.I)
    level = re.fullmatch(r"(?:(?:если|у меня|для|на|уровень|уровня|for|at|what about|level) )*([abc][12])",
                         tail, re.I)
    if count:
        e.top_n = int(count[1])
    elif level:
        e.cefr = level[1].upper()
    elif re.fullmatch(r"без архаизмов|without archaic words", tail, re.I):
        e.exclude_archaic = True
    elif re.fullmatch(r"что (?:мне )?почитать(?: дальше)?|what should i read(?: next)?"
                      r"|(?:посоветуй|порекомендуй|подбери) мне (?:книгу|книги)", tail, re.I):
        pass
    elif (re.fullmatch(r"(?:у|by) [^\d,!?]+", tail, re.I)
          and not re.search(r"\b(?:и|или|and|or|без|кроме|except|not)\b", tail, re.I)
          and (change := edits._change(text)) and change[0] == "author"):
        author = change[1]
        if not (author.author_regex.endswith(",") and (e.author_regex or "").startswith(author.author_regex)):
            e = edits._apply("learning_books", e, *change)
    else:
        return edits._clarify(question, "Уточните автора, уровень или число книг для этой подборки.",
                              "Please specify an author, level or book count for this reading list.")
    return build("learning_books", e)


def _reader_plan(question, params, source):
    if params.get("reason") == "disabled":
        return edits._clarify(question, "Персонализация выключена. Её можно включить в профиле читателя.",
                              "Personalization is off. You can turn it on in your reader profile.")
    if params.get("reason") == "level":
        return edits._clarify(question, "Выберите уровень в профиле читателя или спросите «Какие книги подойдут для B2?».",
                              "Choose a level in your reader profile or ask which books suit you at B2.")
    if params.get("followup"):
        return _reader_edit(question, source, params)
    return build("learning_books", _reader_entity(params))


def _parameters(action, params):
    if action == "reader":
        return _reader_params(params)
    _require(isinstance(action, str) and action in _PARAM_KEYS)
    _require(isinstance(params, dict) and set(params) <= _PARAM_KEYS[action])
    for key, v in params.items():
        if key in ("author", "author2"):
            _require(isinstance(v, str) and re.fullmatch(r"[\w .,'’\-]{1,100}", v) and v.strip())
        if key == "pg_id":
            _require(isinstance(v, str) and re.fullmatch(r"PG[1-9][0-9]{0,8}", v))
    if action == "period":
        _require(all(type(params.get(k)) is int and 1000 <= params[k] <= 2099
                     for k in ("year_from", "year_to")))
        _require(params.get("basis", "auto") in ("auto", "pub_year"))
    return params


def validate(context):
    """Called at both HTTP boundaries, before opening an event stream."""
    if context is None:
        return
    _require(isinstance(context, dict) and type(context.get("version")) is int and context["version"] == 1)
    _require(set(context) <= {"version", "source", "selected", "action", "params"})
    source = context.get("source")
    selected = _word_list(context.get("selected", []))
    if source is not None:
        _require(isinstance(source, dict) and {"id", "words", "scope"} <= set(source)
                 <= {"id", "words", "scope", "compare_question", "previous_question", "previous_answer", "books"})
        _require(isinstance(source["scope"], dict))
        if "previous_question" in source:
            q = source["previous_question"]
            _require("previous_answer" in source and source["scope"] == {}
                     and isinstance(q, str) and 1 <= len(q) <= 512 and q.strip())
        if "previous_answer" in source:
            answer = source["previous_answer"]
            _require(not {"action", "params"} & set(context) and
                     not {"books", "compare_question"} & set(source) and "offers" not in source["scope"]
                     and isinstance(answer, str) and 1 <= len(answer) <= 1600 and answer.strip())
        if "books" in source:
            books = source["books"]
            _require(isinstance(books, list) and 1 <= len(books) <= 20 and "action" not in context
                     and "compare_question" not in source)
            for b in books:
                _require(isinstance(b, dict) and set(b) == {"id", "title", "author"}
                         and isinstance(b["id"], str) and re.fullmatch(_STRING_FIELDS["book_id"], b["id"]))
                for k, size in (("title", 200), ("author", 140)):
                    _require(isinstance(b[k], str) and 1 <= len(b[k]) <= size and b[k].strip()
                             and not re.search(r"[\x00-\x1f\x7f<>]", b[k]))
            _require(len({b["id"] for b in books}) == len(books))
        if "compare_question" in source:
            q = source["compare_question"]
            _require(isinstance(q, str) and 1 <= len(q) <= 512 and q.strip()
                     and source["scope"] == {} and "action" not in context)
        _require(isinstance(source["id"], str) and re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", source["id"]))
        _read_scope(source["scope"])
        _require(set(selected) <= set(_word_list(source["words"])))
    else:
        _require(not selected)
    if "action" in context:
        _parameters(context["action"], context.get("params", {}))
        if context["action"] == "reader":
            _require(not selected and (not source or not source["words"] and
                     source["scope"].get("intent") == "learning_books"))
            if context["params"].get("followup"):
                _require(source and source["scope"].get("cefr") and
                         source["scope"].get("lang_hint", "en") == "en" and
                         set(source["scope"]) <= {"intent", "cefr", "lang_hint", "top_n",
                                                 "author_name", "author_label", "exclude_archaic"})
    else:
        _require("params" not in context)


def _natural(q: str, has_words: bool):
    """UI gestures and short explicit references compile to the same action."""
    text = " ".join(q.casefold().strip(" ?!.").split())
    if years := edits._YEARS.fullmatch(text):
        if has_words:
            return "period", {"year_from": int(years[1]), "year_to": int(years[2]),
                              "basis": "pub_year" if re.search("издани|публикаци|published", text) else "auto"}
    if edits._THESE.search(text) and edits._MODERN.search(text) and edits._USAGE.search(text):
        return "usage", {}
    text = re.sub(r"^(?:(?:а|теперь|пожалуйста|давай|now|please)[, ]+)+", "", text)
    if re.fullmatch(r"(?:(?:оставь|покажи|выбери|отфильтруй) )?(?:только )?(?:самые )?"
                    r"(?:частые|частотные|употребительные|активные|распространённые)"
                    r"(?: слова)?(?: сейчас)?|(?:(?:keep|show) )?only (?:the )?common(?: words)?", text):
        return "common", {}
    if re.fullmatch(r"(?:переведи|перевод|дай перевод|translate)(?: (?:их|все|всё|эти|этих|выбранные|"
                    r"выделенные|слова|слов|на русский|список|them|these|all|words|into russian))*", text):
        return "translate", {}
    if re.fullmatch(r"(?:(?:дай|покажи|приведи|show|give) )?(?:примеры|examples)(?: (?:употребления|"
                    r"использования|для|из книг|для каждого|каждого|из корпуса|них|этих|слов|for each|for them))*", text):
        return "examples", {}
    if re.fullmatch(r"(?:(?:определи|покажи|оцени|какой|дай|show) )?(?:уровень |уровни )?"
                    r"(?:cefr|уровень)(?: (?:у|для|этих|слов|них|каждого|слова|levels?|of these words))*", text):
        return "level", {}
    if m := re.fullmatch(r"(?:сравни(?: их| эти слова| частоты)? с|как часто (?:они|эти слова) встречаются у|"
                         r"compare(?: them| these words)? with) ([\w .,'’\-]{1,100})", text):
        return "compare", {"author": m[1]}
    if has_words and re.fullmatch(r"(?:а )?(?:(?:как )?(?:сейчас|сегодня)|"
                                  r"(?:какие|которые) (?:из них )?(?:часто )?употребляются|what about today)", text):
        return "usage", {}
    return None


def _table_words(tables: list[dict]) -> list[str]:
    """Only a single unambiguous lexical series is actionable. Never scrape Markdown."""
    candidates = []
    for t in tables:
        col = next((c for c in ("word", "token", "lemma", "ngram") if c in t["columns"]), None)
        if col is None:
            continue
        index = t["columns"].index(col)
        values = [row[index] for row in t["rows"]]
        if not all(isinstance(v, str) for v in values):
            return []
        words = list(dict.fromkeys(w.lower() for w in values))
        try:
            candidates.append(_word_list(words))
        except ValueError:
            return []
    return candidates[0] if len(candidates) == 1 else []


@dataclass
class Turn:
    source: dict | None = None
    selected: list[str] = field(default_factory=list)
    action: str = "query"
    params: dict = field(default_factory=dict)

    @classmethod
    def read(cls, context: dict):
        validate(context)
        source = context.get("source")
        if source and "compare_question" in source:
            source = dict(source)
            source["scope"] = recover_comparison_scope(source.pop("compare_question"))
        return cls(source, context.get("selected", []),
                   context.get("action", "query"), context.get("params", {}))

    def resolve(self, question: str) -> QueryPlan | None:
        if self.action == "reader":
            return _reader_plan(question, self.params, self.source)
        source = self.source or {}
        pool = source.get("words", [])
        selected = set(self.selected)
        words = [w for w in pool if not selected or w in selected]
        if self.action == "query":
            from .book_dialogue import book_question, resolve_choice
            plan, operation = resolve_choice(question, source, words)
            if plan:
                self.action = "edit"
                return plan
            if operation:
                self.action = operation
            else:
                plan, inherited = book_question(question, source)
                if plan:
                    if inherited:
                        self.action = "edit"
                    return plan
        if self.action == "query" and source.get("scope", {}).get("intent") == "author_compare":
            from .pair_context import continue_pair
            if plan := continue_pair(question, source["scope"]):
                self.action = "edit"
                return plan
        if self.action == "query":
            from .word_lists import book_words_plan, sort_plan
            plan = (sort_plan(question, words, _read_scope(source.get("scope", {})))
                    or book_words_plan(question, source.get("scope", {})))
            if plan:
                self.action = "edit"
                return plan
        if self.action == "query":
            command = _natural(question, bool(words))
            if command:
                self.action, self.params = command
        if self.action != "query":
            limit = 30 if self.action in ("level", "translate") else 50
            if not 1 <= len(words) <= limit:
                return edits._clarify(question, f"Выберите в списке от 1 до {limit} английских слов.",
                                      f"Please select 1–{limit} English words in a list.")
            if self.action == "usage":
                return QueryPlan("word_usage_reference", Entities(), [
                    PlanStep("word_usage_reference", {"words": words})], expected_cost="cheap")
            if self.action == "period":
                a, b = self.params["year_from"], self.params["year_to"]
                if not 1000 <= a <= b <= 2099:
                    return edits._clarify(question, "Уточните порядок и диапазон годов (1000–2099).",
                                          "Please check the order and range of years (1000–2099).")
                return QueryPlan("word_timeline", Entities(year_from=a, year_to=b), [
                    PlanStep("word_freq_timelines", {"words": words, "bucket_years": 25,
                              "basis": self.params.get("basis", "auto"), "year_from": a, "year_to": b})])
            from scripts.v2.research_tools import plan_action
            return plan_action(question, self.action, words, self.params)
        if words and history._is_export_followup(question):
            self.action = "export"
            e = edits.extract(question)
            e.raw_misc.update(_prior_words=words, _prior_words_total=len(words))
            return build("export_word_list", e)
        if words and history._is_define_followup(question):
            if len(words) > 10:
                return edits._clarify(question, "Выберите до 10 слов для подробных определений.",
                                      "Select up to 10 words for detailed definitions.")
            self.action = "define"
            e = Entities(raw_misc={"raw_text": question, "_prior_words": words,
                                   "_prior_words_total": len(words)})
            return build("translate_word_list", e)
        scope = _read_scope(source.get("scope", {}))
        if switched := edits.author_transition(question, scope):
            self.action = "edit"
            return switched
        transition = edits.reading_transition(question, scope)
        if transition is not None:
            plan, inherited = transition
            if inherited:
                self.action = "edit"
            return plan
        if scope:
            label, e = scope
            if history._is_propn_removal(question) and label == "author_vocab":
                self.action = "edit"
                e.raw_misc["_propn_strict"] = True
                return build(label, e)
            if history.is_expansion_followup(question) and label != "word_contexts":
                self.action = "edit"
                e.top_n = max(30, e.top_n or 0)
                return build(label, e)
        if change := edits._change(question):
            if change[0] == "unknown":
                return edits._clarify(question, "Уточните название книги или номер издания PG.",
                                      "Please identify the book by title or PG edition ID.")
            if scope:
                label, e = scope
                if new := edits._apply(label, e, *change):
                    self.action = "edit"
                    return build(label, new)
            if change[0] == "reading" and change[1].country:
                return edits._clarify(question, "Уточните, что подобрать по стране — книги или авторов?",
                                      "Which should I filter by country, books or authors?")
        # Fresh seeds (including explicit word lists) never consume an old answer.
        return edits.resolve(question, [], reading_checked=True)

    def finish(self, plan: QueryPlan, results, partial: bool, *, answer="") -> dict:
        if partial:
            return {"version": 1, "result": None, "keep": True}
        if plan.intent == "book_readability_compare" and plan.entities.raw_misc.get("author_pair"):
            from scripts.v2.pair_evidence import pair_table
            joined = pair_table(plan, results)
            tables = [joined] if joined else []
        elif self.action == "reader":
            from scripts.v2.reader_evidence import reader_table
            ranked = reader_table(plan, results)
            tables = [ranked] if ranked else []
        elif plan.entities.raw_misc.get("_sort"):
            from .word_lists import sorted_result
            try:
                tables = [t for r in results for t in extract_tables(r.tool, sorted_result(plan, r).data)]
            except (AttributeError, KeyError, TypeError, ValueError):
                # The answer says that the rows are unavailable. Keep the
                # branch on its source instead of saving a different list.
                return {"version": 1, "result": None, "keep": True}
        elif (joined := word_table(plan, results)) is not None:
            tables = [joined]
        else:
            tables = [table for r in results if r.ok for table in extract_tables(r.tool, r.data)]
        words = _table_words(tables)
        if self.action in ("define", "export"):
            words = list(plan.entities.raw_misc["_prior_words"])
        scope = _scope(plan, results)
        # Derived word lists are snapshots in the same branch. Keep its
        # original filters, not the unrelated latest turn in the transcript.
        if self.source and self.action in {"common", "usage", "level", "translate", "define", "export"}:
            scope = dict(self.source["scope"])
        if plan.intent in {"book_about", "book_examples", "book_editions"} and not scope:
            return {"version": 1, "result": None}
        # A menu belongs to a single completed answer. Never inherit it
        # from a parent, even if the analysis retains the same subject.
        scope.pop("offers", None)
        if scope and answer:
            from .dialogue_choices import extract_offers
            if plan.intent == "book_about":
                from scripts.v2.book_response import book_offers
                offers = book_offers(answer)
            else:
                offers = extract_offers(answer)
            if offers:
                scope["offers"] = offers
        if not words and not scope and not tables:
            return {"version": 1, "result": None}
        result = {"id": uuid.uuid4().hex, "intent": plan.intent, "words": words,
                  "kind": "words" if words else "scope", "scope": scope, "action": self.action,
                  "parent_id": self.source["id"] if self.source and self.action != "query" else None}
        if tables and len(json.dumps(tables, ensure_ascii=False, default=str).encode()) <= 65536:
            result["tables"] = tables
        return {"version": 1, "result": result}
