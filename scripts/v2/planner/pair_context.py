"""Carry two ordered authors across changes of task, never inferred from prose."""
from __future__ import annotations

import re

from . import history
from .entities import Entities
from .pair_reading import _subjects, may_compare_reading, pair_plan
from .plan import build

_COMPARISON = re.compile(
    r"(?:(?:а|и|теперь|покажи|дай|сравни|снова|вернись к|что|какие|у них|их|у обоих|"
    r"этих авторов|в чём|в чем|чем|по|как|ли|они|к|кто|них|из|"
    r"and|now|compare|their|the|show|me|what|about|are|both|of|these|authors|in|terms|by) )*"
    r"(?:(?:фирменные|характерные|типичные|общие|отличительные|signature|distinctive|common) )?"
    r"(слов[ао]|словарь|лексик[аеиу]|стил[ьюея]|прилагательные|существительные|глаголы|наречия|"
    r"стилистически|похожи|общего|words|vocabulary|style|adjectives|nouns|verbs|adverbs)"
    r"(?: (?:у них|у обоих|у каждого|по стилю|из них|for both|do they share|in common))*", re.I)

_POS = {word: tag for tag, words in (("ADJ", ("прилагательные", "adjectives")),
                                     ("NOUN", ("существительные", "nouns")),
                                     ("VERB", ("глаголы", "verbs")),
                                     ("ADV", ("наречия", "adverbs"))) for word in words}


def continue_pair(question: str, scope: dict):
    from .research import _literal_selector
    names = scope["authors"]
    # A number of words and a number of books are different parameters.
    reading = scope if scope.get("reading") else {"intent": "author_compare", "authors": names}
    q = " ".join(question.strip(" .!?").casefold().replace(",", " ").split())
    more = bool(re.fullmatch(r"(?:(?:а|и|теперь|покажи|дай|show|give|me) )*"
                             r"(?:ещ[её]|больше|more|все|all)(?: книг[иа]?| books| слов| words)?", q))
    if more and scope.get("reading") and not q.endswith(("слов", "words")):
        return pair_plan("по 3 книги", reading)
    compare = _COMPARISON.fullmatch(q)
    if not compare and not more and not may_compare_reading(q):
        # A selection such as "the second one" keeps the current analysis.
        # Never replace a vocabulary operation with an unrelated book list.
        rest, sides = _subjects(q, names)
        if sides and len(sides) == 1:
            rest = re.sub(r"\b(?:у|автора|by|of|the|author|one)\b", " ", rest)
            rest = " ".join(rest.split())
            lexical = _COMPARISON.fullmatch(rest)
            if lexical or not scope.get("reading") and rest in ("", "а", "теперь", "а теперь", "and", "what about"):
                name = names[sides.pop()]
                tag = _POS.get(lexical[1]) if lexical else None
                return build("author_vocab", Entities(
                    author_regex=_literal_selector(name) + "$",
                    pos_filter=[tag] if tag else scope.get("pos_filter"),
                    top_n=None if scope.get("reading") else scope.get("top_n")))
    if compare or (more and not scope.get("reading") and not q.endswith(("книг", "книги", "books"))):
        tag = _POS.get(compare[1]) if compare else None
        pos = [tag] if tag else scope.get("pos_filter") if more else None
        count = min(100, max(30, 2 * (scope.get("top_n") or 20))) if more else None
        selectors = [_literal_selector(n) + "$" for n in names]
        e = Entities(author_regex=selectors[0], multi_author_regex=selectors[1:],
                     top_n=count, pos_filter=pos)
        return build("author_compare", e)
    return pair_plan(question, reading)


def transcript_pair(question, transcript):
    """Legacy API clients have no card. Only replay adjacent, unbroken edits."""
    from .research import recover_comparison_scope, _scope
    rows = transcript[-12:]
    if not rows or rows[-1].get("role") != "assistant":
        return None
    pending = []
    for i in range(len(rows) - 1, 0, -2):
        u, a = rows[i-1:i+1]
        if (u.get("role") != "user" or a.get("role") != "assistant"
                or not a.get("content") or a.get("partial")):
            break
        text = u.get("content", "")
        if not isinstance(text, str) or not text or len(text) > 512:
            break
        if history.is_repeat_request(text):
            continue
        scope = recover_comparison_scope(text)
        if scope:
            for edit in reversed(pending):
                p = continue_pair(edit, scope)
                if not p or p.intent not in {"book_readability_compare", "author_compare"}:
                    return None
                scope = _scope(p)
            return continue_pair(question, scope)
        pending.append(text)
    return None
