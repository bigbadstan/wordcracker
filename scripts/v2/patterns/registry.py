"""PATTERNS / TOKEN_SETS — central registry of regexes & token-set predicates.

Two kinds of entries:

  * `CompiledPattern`  — a `re.Pattern` plus declared positive / negative
    test cases. Iterated by `tests/v2/test_patterns.py` — every positive
    MUST match, every negative MUST NOT. A pattern without ≥2 of each
    is a build error.

  * `TokenSet` — a `frozenset[str]` predicate (membership-check), with
    positive members and negative non-members. Used for the
    `NON_FIRST_NAME_TOKENS` style stop-list that previously diverged
    between modules.

The cases live in `cases.py` to keep this file readable. Adding a new
pattern is one entry here + cases there + nothing else.

Phase 3 / REFACTOR_BRIEF.md, "Регекс-харнесс".
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from scripts.v2.patterns.cases import (
    CANONICAL_FORMAT_NEGATIVES,
    CANONICAL_FORMAT_POSITIVES,
    NON_FIRST_NAME_NEGATIVES,
    NON_FIRST_NAME_POSITIVES,
    READING_CASES,
)


@dataclass(frozen=True)
class CompiledPattern:
    """A regex bound to its positive / negative test cases.

    `positives` — strings that the pattern MUST match (finditer ≥ 1 hit).
    `negatives` — strings that the pattern MUST NOT match (finditer == 0).

    The brief: «Паттерн без negatives[] = ошибка сборки.» That is
    enforced by `test_patterns.py`, not at runtime — we don't want
    import-time test infrastructure.
    """
    name: str
    pattern: re.Pattern
    positives: tuple[str, ...]
    negatives: tuple[str, ...]
    description: str = ""


@dataclass(frozen=True)
class TokenSet:
    """A frozenset[str] membership predicate, bound to its cases.

    `positives` — strings that MUST be in the set.
    `negatives` — strings that MUST NOT be in the set.
    """
    name: str
    tokens: frozenset[str]
    positives: tuple[str, ...]
    negatives: tuple[str, ...]
    description: str = ""


# ============================================================
# Regex definitions
# ============================================================

# CANONICAL_FORMAT — explicit «Surname, First [Middle...]» pattern.
#
# Surname: 2+ letters NO SPACES (single token), followed by comma.
# First name(s): letters + dots/spaces (e.g. "H. G." with two initials).
# Lookahead doesn't break on dot — allows "h. g." capture; breaks on
# other punctuation / end-of-string.
#
# CRITICAL: This regex is permissive. The CALLER must additionally
# require that the captured surname is a known author alias — without
# that gate, ordinary RU text like «слова, которые» matches and pollutes
# author extraction (R-22 root cause). The negative cases below verify
# the regex shape, not the alias check.
CANONICAL_FORMAT_RE = re.compile(
    r"\b([a-zа-яёA-ZА-ЯЁ']{2,}),\s+([a-zа-яёA-ZА-ЯЁ][a-zа-яёA-ZА-ЯЁ. ]+?)"
    r"(?=[\s,;:!?]|$|\s*$)",
)


# Keep targets anchored to an actual reading question. A CEFR letter by
# itself also occurs in vocabulary and readability requests.
_READ_QUESTION = (
    r"(?:(?:что|какие\s+книги)\s+(?:(?:мне|можно|стоит|лучше|нам)\s+){0,2}(?:по)?читать"
    r"|(?:хочу|посоветуешь|посоветуете)\s+почитать"
    r"|what\s+(?:(?:can|should|could)\s+(?:i|we)|to)\s+read)"
)
BOOK_SIGNATURE_POS_RE = re.compile(
    r"\b(?:прилагательн\w+|существительн\w+|глагол\w*|наречи\w*|слова)\s+"
    r"характерны\s+для\s+(?:(?:книги|романа|повести)\s+)?"
    r"(?:«[^»]+»|\"[^\"]+\"|“[^”]+”|(?-i:[A-Z][a-z]+(?:\s+(?:[A-Z][a-z]+|of|the|and)){2,}))", re.I,
)
READING_LEVEL_RE = re.compile(
    rf"\b{_READ_QUESTION}\b.{{0,65}}\b[abc][12]\b|"
    rf"\b[abc][12]\b.{{0,65}}\b{_READ_QUESTION}\b|"
    r"\b(?:книги|романы)\s+(?:на\s+\w+(?:\s+языке)?\s+)?"
    r"(?:подойдут\s+)?для\s+(?:уровн\w+\s+)?[abc][12]\b|"
    r"\b(?:книги|романы)\s+на\s+\w+(?:\s+языке)?\s+[abc][12]\b|"
    r"\b(?:books|novels)\s+(?:in\s+\w+\s+)?for\s+(?:level\s+)?[abc][12]\b|"
    r"\b(?:книги|романы|книг)\s+\w+\s+(?:авторов|писателей)\s+"
    r"(?:для|на|с)\s+(?:уровн\w+\s+)?[abc][12]\b", re.I,
)
READING_CORRECTION_RE = re.compile(
    r"^\s*(?:(?:не|нет)[,\s]+)?(?:именно|только|лучше)\s+"
    r"(?:книг[иу]|роман[ыа]?|произведения)\b|"
    r"^\s*(?:а\s+)?(?:теперь|сейчас|now)\s+(?:(?:для|for)\s+)?"
    r"(?:[abc][12]|(?:только\s+)?\w+[сц]ких(?:\s+авторов)?)\s*[.!?]*\s*$", re.I,
)
POS_CORRECTION_RE = re.compile(
    r"^\s*(?:а\s+)?(?:теперь\s+)?(?:прилагательные|существительные|глаголы|наречия)"
    r"\s*[.!?]*\s*$", re.I,
)
WORD_NEIGHBOURS_RE = re.compile(
    r"\bслова\s+(?:(?:стоят|встречаются|идут|находятся|обычно|часто|чаще(?:\s+всего)?)\s+){0,3}"
    r"рядом\s+со?\s+(?!словами\b)(?:словом\s+)?"
    r"[\"'«“‘]?(?P<word>[a-zа-яё-]{2,30})\b", re.I,
)
WORD_SENTENCE_RE = re.compile(
    r"^\s*(?:что\s+значит|что\s+означает|значение\s+слова|what\s+does|meaning\s+of)\s+"
    r"(?:(?:слово|the\s+word)\s+)?[\"'«“]?(?P<word>[a-zа-яё-]{2,30})[\"'»”]?\s+"
    r"(?:mean\s+)?(?:в\s+(?:предложении|контексте)|in\s+(?:the\s+)?sentence)"
    r"\s*:?\s+(?P<sentence>.+)$", re.I | re.S,
)
BOOK_LANGUAGE_RE = re.compile(
    r"\b(?:(?P<en>английск\w+|english)|(?P<ru>русск\w+|russian)|"
    r"(?P<fr>французск\w+|french)|(?P<de>немецк\w+|german)|"
    r"(?P<es>испанск\w+|spanish)|(?P<it>итальянск\w+|italian))"
    r"\s+(?:книг\w*|роман\w*|books?|novels?)\b", re.I,
)
BOOK_ORIGIN_RE = re.compile(
    rf"{BOOK_LANGUAGE_RE.pattern}\s+(?:by\s+)?"
    r"(?:\w+ск\w+|русских|british|american|english|french|russian|german|spanish|italian)"
    r"\s+(?:авторов|писателей|authors?|writers?)\b", re.I,
)
LANGUAGE_ONLY_RE = re.compile(
    r"\b(?:(?:[abc][12]|уровень|учу|изучаю|изучения|на|по)\s+"
    r"(?:английск(?:ого|ий|ом|ому)|english)|"
    r"(?:in|learning|learn|studying)\s+english|"
    r"english\s+(?:learners?|level|language|books?|vocabulary|[abc][12]))\b", re.I,
)
EXPLICIT_TEXT_LANGUAGE_RE = re.compile(
    r"\b(?:на|in)\s+(?:(?P<en>английском|english)|(?P<ru>русском|russian)|"
    r"(?P<fr>французском|french)|(?P<de>немецком|german)|"
    r"(?P<es>испанском|spanish)|(?P<it>итальянском|italian))\b", re.I,
)

# The target of a translation is an output language. It never says where an
# author comes from or which language the books are in.
TRANSLATION_TARGET_RE = re.compile(
    r"\bна\s+(?:русский|английский|французский|немецкий|испанский|итальянский)\b"
    r"(?!\s+(?:роман|рассказ|манер|лад|стил|текст))(?:\s+язык\b)?|"
    r"\b(?:русск|английск|французск|немецк|испанск|итальянск)\w+\s+перевод\w*|"
    r"\b(?:in)?to\s+(?:russian|english|french|german|spanish|italian)\b"
    r"(?!\s+(?:authors?|writers?|novels?|books?|literature|stories))|"
    r"\b(?:russian|english|french|german|spanish|italian)\s+translations?\b", re.I,
)
# A number or a study adjective is required. Frequent, signature and archaic
# words of a book are different analyses with their own tools.
_STUDY_ADJ = (
    r"(?:полезн|нужн|важн|интересн|нов|незнаком|сложн|трудн|учебн|английск)\w*"
)
_WORD_COUNT = r"(?:\d{1,3}|пару|несколько|три|четыре|пять|шесть|семь|восемь|девять|десять)"
BOOK_STUDY_WORDS_RE = re.compile(
    rf"(?<!топ-)(?<!топ )\b(?:{_WORD_COUNT}\s+(?:{_STUDY_ADJ}\s+){{0,2}}|(?:{_STUDY_ADJ}\s+){{1,2}})"
    r"слов[ао]?\s+(?:(?:уровня\s+)?[abc][12]\s+)?из\s+"
    r"(?:(?:книги|романа|повести|рассказа|этой|этого|данной|данного|не[её]|него)\b|[«\"“]|[a-z])|"
    r"\b(?:\d{1,3}\s+)?(?:useful|important|interesting|new|difficult|unfamiliar)\s+words\s+from\b|"
    r"\b\d{1,3}\s+words\s+from\s+(?:this|the)\s+(?:book|novel|story)\b", re.I,
)
# «число вхождений у автора» names a column of a table, not a word to look up.
WORD_MENTIONS_RE = re.compile(
    r"\bнайди\s+упоминани\w+|найди\s+(?:где\s+)?(?:говорится|описыва\w+)\s+(?:про|о|об)\s+|"
    r"find\s+mentions?\s+of|\bупоминани\w+\s+\w+|"
    r"\bвхождени\w+\s+(?!(?:у\s+(?:автора|него|не[её])|"
    r"(?:в|во)\s+(?:вс[её]м\s+)?(?:корпусе|книге|тексте|романе)|и)\b)(?:слова\s+)?\w+|"
    r"\bвстречаемост\w+\s+\w+|\b(?:mentions?|occurrences?)\s+of\s+\w+", re.I,
)


def conflicting_book_languages(text: str) -> bool:
    """Distinguish two exclusive language requirements from alternatives or origin."""
    if not re.search(r"\b(?:книг\w*|роман\w*|books?|novels?)\b", text, re.I):
        return False
    previous = None
    for current in EXPLICIT_TEXT_LANGUAGE_RE.finditer(text):
        if not re.search(r"\b(?:только|only)\s+$", text[:current.start()], re.I):
            continue
        if (previous and previous.lastgroup != current.lastgroup
                and re.fullmatch(r"\s*,?\s*(?:и|and)\s+(?:только|only)\s+",
                                 text[previous.end():current.start()], re.I)):
            return True
        previous = current
    return False


BOOK_POPULARITY_RE = re.compile(
    r"\bсам(?:ые|ых)\s+(?:популярн|скачиваем)\w*\s+книг(?:и)?\b", re.I,
)
BOOK_COUNT_RE = re.compile(
    r"\b([1-9]\d?|две|три|четыре|пять|шесть|семь|восемь|девять|десять)\s+"
    r"(?:(?:самые|самых)\s+)?(?:(?:популярн|скачиваем)\w*\s+)?книг(?:и)?\b", re.I,
)
WORD_TREND_RE = re.compile(
    r"\bчастота\s+слова\b.{1,30}\bпо\s+(?:годам|десятилетиям|эпохам|периодам)\b|"
    r"\b(?:(?:из)?менял[аи]сь|(?:из)?менил[аи]сь|меняется|динамик[ау])\s+"
    r"частот[аыу]\s+слова\b|"
    r"\bfrequency\s+of\s+(?:the\s+)?word\b.{1,45}\b"
    r"(?:change\w*|over\s+time|\d{2}th\s+century)\b", re.I,
)


# ============================================================
# Token-set definitions
# ============================================================

# NON_FIRST_NAME_TOKENS — stop-words that may appear before a surname
# but are NOT first names (prepositions, particles, verb forms).
#
# Previously duplicated in:
#   - scripts/v2/entity_resolver_v6/mentions.py (without punctuation)
#   - scripts/v2/entity_resolver_v6/main.py    (with punctuation)
# Now: ONE definition, with the union of both (punctuation included —
# main.py needed it to handle author lists separated by «—», «:», etc.).
NON_FIRST_NAME_TOKENS: frozenset[str] = frozenset({
    # Russian prepositions / conjunctions
    "и", "а", "но", "у", "в", "на", "от", "из", "к", "с", "о",
    # Russian wh-words
    "что", "как", "почему", "зачем", "когда", "где", "куда",
    # Russian imperatives / common verbs
    "сравни", "напиши", "покажи", "дай", "найди", "слова",
    "слов", "книги", "книг", "автор", "авторы", "автора",
    "написал", "написала", "написали",
    # English prepositions / function words
    "by", "of", "and", "or", "the", "a", "an", "from", "to",
    "books", "author", "authors", "compare", "show", "give",
    "find", "wrote", "works",
    # Punctuation / separators that may appear between authors
    # (formerly only in main.py — merging the two stop-lists picks this up)
    "—", "-", ":", ";",
})


# ============================================================
# Registries
# ============================================================

PATTERNS: dict[str, CompiledPattern] = {
    **{
        name: CompiledPattern(name, pattern, *READING_CASES[name])
        for name, pattern in (
            ("book_signature_pos", BOOK_SIGNATURE_POS_RE),
            ("reading_level", READING_LEVEL_RE),
            ("reading_correction", READING_CORRECTION_RE),
            ("pos_correction", POS_CORRECTION_RE),
            ("word_sentence", WORD_SENTENCE_RE),
            ("word_neighbours", WORD_NEIGHBOURS_RE),
            ("book_language", BOOK_LANGUAGE_RE),
            ("book_origin", BOOK_ORIGIN_RE),
            ("language_only", LANGUAGE_ONLY_RE),
            ("explicit_text_language", EXPLICIT_TEXT_LANGUAGE_RE),
            ("book_popularity", BOOK_POPULARITY_RE),
            ("book_count", BOOK_COUNT_RE),
            ("word_trend", WORD_TREND_RE),
            ("translation_target", TRANSLATION_TARGET_RE),
            ("book_study_words", BOOK_STUDY_WORDS_RE),
            ("word_mentions", WORD_MENTIONS_RE),
        )
    },
    "canonical_format": CompiledPattern(
        name="canonical_format",
        pattern=CANONICAL_FORMAT_RE,
        positives=CANONICAL_FORMAT_POSITIVES,
        negatives=CANONICAL_FORMAT_NEGATIVES,
        description=(
            "«Surname, FirstName» canonical form. Permissive — caller "
            "must additionally check that surname is a known alias."
        ),
    ),
}


TOKEN_SETS: dict[str, TokenSet] = {
    "non_first_name_tokens": TokenSet(
        name="non_first_name_tokens",
        tokens=NON_FIRST_NAME_TOKENS,
        positives=NON_FIRST_NAME_POSITIVES,
        negatives=NON_FIRST_NAME_NEGATIVES,
        description=(
            "Stop-list of tokens that look like first-name candidates "
            "but are actually prepositions / particles / verb forms / "
            "punctuation separators."
        ),
    ),
}


__all__ = [
    "CANONICAL_FORMAT_RE",
    "NON_FIRST_NAME_TOKENS",
    "PATTERNS",
    "TOKEN_SETS",
    "CompiledPattern",
    "TokenSet",
]
