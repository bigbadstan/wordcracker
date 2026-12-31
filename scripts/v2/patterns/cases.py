"""Positive / negative test cases for every pattern in the registry.

Rule R5: «Каждый регекс — в реестре, с позитивными И негативными кейсами.
Правка/добавление паттерна без негативного кейса, который мотивировал
правку, не принимается. Тот запрос, что баг породил, — становится
негативным тестом.»

Each addition to the patterns registry must add an entry here. The
queries that motivated R-22, E13, E20–E22 fixes are recorded as the
negative-case anchors below.
"""
from __future__ import annotations


# ============================================================
# CANONICAL_FORMAT_RE
# ============================================================

# Strings the pattern MUST match.
CANONICAL_FORMAT_POSITIVES: tuple[str, ...] = (
    # Bare canonical form
    "Doyle, Arthur Conan",
    # Single first-name token
    "Tolstoy, Leo",
    # Initials with dots
    "Wells, H. G.",
    # Lowercase normalized (typical post-normalize_query input)
    "doyle, arthur conan",
    # Inside a larger query (finditer should still hit)
    "какие книги у Doyle, Arthur Conan",
)

# Strings the pattern MUST NOT match.
#
# The first three are the R-22 anchors — ordinary RU text where a comma
# is just punctuation, not a Surname/First boundary. Before R-22 these
# leaked as fake CANONICAL_FORMAT mentions and corrupted author
# extraction. Now: surname token after the comma must look like a name,
# and the caller's alias-gate rejects what passes the shape check.
CANONICAL_FORMAT_NEGATIVES: tuple[str, ...] = (
    # No comma at all
    "Christopher Marlowe",
    # Comma followed by single short letter (under min length)
    "a, b",
    # Empty / whitespace
    "",
    "   ",
)


# ============================================================
# NON_FIRST_NAME_TOKENS
# ============================================================

# Tokens that MUST be in the set (stop-words).
NON_FIRST_NAME_POSITIVES: tuple[str, ...] = (
    # Russian preposition — "у Толстого"
    "у",
    # Russian conjunction
    "и",
    # English preposition — "books by Wells"
    "by",
    # Russian wh-word — "что у Толстого"
    "что",
    # Verb form — "написал Толстой"
    "написал",
    # Punctuation separator — author list «Толстой — Достоевский»
    # (formerly only in main.py's copy; merged into the canonical set)
    "—",
    # English article
    "the",
)

# Tokens that MUST NOT be in the set (real first-name candidates).
#
# The first three are the E13 / B-R17-1 negative anchors — these are
# actual first names that the resolver must treat as disambiguators,
# not stop-words. If any of these slip into NON_FIRST_NAME_TOKENS, then
# «Christopher Marlowe» / «Basil Wells» / «Carolyn Wells» stop resolving
# to their specific canonical and fall back to clarify — the E13 regression.
NON_FIRST_NAME_NEGATIVES: tuple[str, ...] = (
    "christopher",
    "basil",
    "carolyn",
    "h.",       # initial — "H. G. Wells" extraction relies on it
    "arthur",
    "leo",
)


READING_CASES = {
    "book_signature_pos": (
        ("Какие прилагательные характерны для «Dracula»?",
         "Какие прилагательные характерны для The Picture of Dorian Gray?",
         'Слова характерны для романа "Frankenstein"'),
        ("Какие слова характерны для Уайльда?", "Частые глаголы в «Dracula»"),
    ),
    "reading_level": (
        ("что можно почитать с уровнем C1?", "я на B2, что мне читать?",
         "What can I read at B1?", "книги британских авторов для B2",
         "Какие книги на английском подойдут для B1?"),
        ("слова уровня B1 из книги", "что почитать?", "B1 English vocabulary"),
    ),
    "reading_correction": (
        ("не, именно книги американских авторов", "Нет, только романы",
         "Теперь B2", "А теперь только британских"),
        ("какие книги у Дойла", "нет, именно слова"),
    ),
    "pos_correction": (
        ("А существительные?", "Теперь глаголы"),
        ("Какие существительные?", "Глаголы Уайльда"),
    ),
    "word_neighbours": (
        ("Какие слова стоят рядом со sea у Melville?", "Слова рядом со словом «fog»"),
        ("Слова рядом со словами fear и terror", "Покажи примеры слова sea"),
    ),
    "word_sentence": (
        ("Что значит bank в предложении The boat reached the bank?",
         "What does bank mean in the sentence I went to the bank?"),
        ("Что значит bank?", "Покажи примеры слова bank в Дракуле"),
    ),
    "book_language": (
        ("английские книги", "French novels"),
        ("английские авторы", "books by French writers"),
    ),
    "book_origin": (
        ("Французские книги американских авторов", "English books by French authors"),
        ("книги американских авторов", "French authors"),
    ),
    "language_only": (
        ("B1 английского", "учу английский", "на английском", "English learners"),
        ("English literature", "книги английских авторов", "британских авторов"),
    ),
    "explicit_text_language": (
        ("книги на французском", "British authors in German", "на английском языке"),
        ("English authors", "в русской литературе", "in Germany"),
    ),
    "book_count": (
        ("три самые популярные книги", "покажи 5 самых скачиваемых книг"),
        ("топ авторов по количеству книг", "после 1900 книги", "B1 книги"),
    ),
    "book_popularity": (
        ("5 самых скачиваемых книг", "три самые популярные книги"),
        ("самые популярные авторы", "самая популярная книга"),
    ),
    "word_trend": (
        ("как менялась частота слова wind", "динамика частоты слова «wind»",
         "How did the frequency of the word wind change?"),
        ("популярные слова XIX века", "частота слова wind в Dracula"),
    ),
    # QA 3.0.4, WC-01. The target language selected Russian authors.
    "translation_target": (
        ("с переводом на русский", "переведи на английский язык", "с русским переводом",
         "translate them into Russian", "with Russian translations"),
        ("книги русских авторов", "на русском языке", "похоже на русский роман",
         "compare Dickens to Russian authors", "Russian novels"),
    ),
    "book_study_words": (
        ("Дай 5 полезных слов из этой книги для уровня B1",
         "Дай 5 полезных слов из книги The Picture of Dorian Gray Оскара Уайльда",
         "полезные слова из «Dracula»", "пять слов из романа Dracula",
         "10 useful words from Dracula", "5 words from this book"),
        ("топ-5 слов из книги Dracula", "5 самых частых слов из книги Dracula",
         "фирменные слова из книги Dracula", "какие слова из книги устарели",
         "Дай 5 книг Оскара Уайльда", "книги для B1"),
    ),
    # QA 3.0.4, WC-03. A list of metrics was read as a word search.
    "word_mentions": (
        ("вхождения слова fog", "упоминания fog", "occurrences of fog",
         "найди упоминания битой посуды"),
        ("с числом вхождений у автора и в корпусе", "число вхождений в корпусе",
         "сколько вхождений и какой LogRatio"),
    ),
}
