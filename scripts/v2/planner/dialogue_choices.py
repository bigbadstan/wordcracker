"""Bounded recovery of old, unstructured notebook choices.

Return only a position, a closed set of labels, or an edition identifier.
Never use model prose as a question, author selector or tool argument.
"""
from __future__ import annotations

import re


_NUMBERS = {w: n for n, row in enumerate((
    "ноль нуль zero",
    "один одна одно первый первая первое первого первую one first",
    "два две второй вторая второе второго вторую two second",
    "три третий третья третье третьего третью three third",
    "четыре четвертый четвертая четвертое четвертого четвертую four fourth",
    "пять пятый пятая пятое пятого пятую five fifth",
    "шесть шестой шестая шестое шестого шестую six sixth",
    "семь седьмой седьмая седьмое seven seventh",
    "восемь восьмой восьмая восьмое eight eighth",
    "девять девятый девятая девятое nine ninth",
    "десять десятый десятая десятое ten tenth",
)) for w in row.split()}
_CHOICE = re.compile(
    r"(?:(?:да|ок|хорошо|пожалуйста|yes|ok|okay|please),? )?"
    r"(?:(?:я хочу|хочу|давай(?:те)?|выбираю|выбери|беру|покажи|мой выбор|"
    r"i want|i choose|i pick|i'll take|i'd like|i would like|let's do|let's go with|"
    r"go with|choose|select|pick|show me)[:,]? )?"
    r"(?:the )?(?:(?:вариант|пункт|опция|опцию|ответ|шаг|option|choice|item|step) )?"
    r"(?:(?:номер|number|no\.) |[№#] ?)?"
    r"(?:(?P<num>[0-9]{1,3})(?:-?(?:й|я|е|ый|ой|ий|ая|ое)|st|nd|rd|th)?|(?P<word>[a-zа-я]+))"
    r"(?: (?:вариант|пункт|опцию|ответ|шаг|option|choice|item|step|one))?"
    r"(?:,? (?:пожалуйста|please))?")


def choice_index(question: str) -> int | None:
    """Parse the entire utterance. Bounds belong to the selected card."""
    if not isinstance(question, str) or not 1 <= len(question) <= 120:
        return None
    q = " ".join(question.casefold().replace("ё", "е").replace("’", "'").split())
    m = _CHOICE.fullmatch(q.rstrip(" .!?…)"))
    if not m:
        return None
    return int(m["num"]) if m["num"] is not None else _NUMBERS.get(m["word"])


_PROMPT = re.compile(
    r"(?:^|(?<=[.!?])(?<!\d\.) ) {0,3}(?:#{1,6} )?(?:"
    r"(?:(?:если )?хотите,? )?(?:я )?(?:(?:дальше|следующим шагом|затем) )?могу"
    r"(?: (?:следующим шагом|дальше|ещ[её]|также|предложить|сделать следующее)){0,2}|"
    r"хотите(?:,? чтобы я| продолжить)?|что (?:хотите )?(?:сделать|посмотреть|показать) дальше|"
    r"что дальше|следующие шаги|выберите (?:один из вариантов|вариант|следующий шаг)|"
    r"(?:if you(?:'d)? (?:like|want),? )?(?:next,? )?i (?:can|could)"
    r"(?: (?:also|next|do the following)){0,2}|would you like(?: me to| to)?|"
    r"what (?:would you like to do )?next|next steps|choose (?:one|an option))"
    r" *[?:] *(?=\s|[0-9]|$)", re.I | re.M)
_MARKER = re.compile(r"(?<!\S)([0-9]{1,2})[.)]\s+")
_RU_BOOK = r"(?: (?:в |из |для )?(?:этой |этого )?(?:книги|книге|текста|тексте|произведения))?"
_EN_BOOK = r"(?: (?:of|from|in|for) (?:the|this) (?:book|text))?"
_RU_WORDS = r"(?:(?:этих|выбранных|данных) )?слов(?: из (?:этой книги|списка|таблицы|текста))?"
_EN_WORDS = r"(?:(?:the|these|selected) )?words(?: from (?:this book|the list|the text))?"
_NAME_PART = r"(?:[A-ZА-ЯЁÀ-ÖØ-Þ](?:[a-zа-яёà-öø-ÿ'’-]{1,30}|\.)?)"
_NAME = rf"(?-i:{_NAME_PART}(?:,? {_NAME_PART}){{0,4}})"
# A legacy offer may repeat the book title. Validate its form but never
# capture it: the selected card supplies the only usable edition reference.
_TITLE = r"[\w][\w ,.'’–—-]{0,149}"
_QUOTED_TITLE = rf'(?:«{_TITLE}»|“{_TITLE}”|"{_TITLE}")'
_RULES = (
    ("editions",
     r"(?:найти|посмотреть|показать) другие издания этой книги"
     r"(?: \(второй матч из 2\))?"
     r"|(?:find|show|see) other editions of (?:the|this) book"),
    ("examples",
     r"(?:(?:найти|показать|подобрать|привести|посмотреть|дать) )?примеры"
     rf"(?: (?:употребления|использования))?(?: {_RU_WORDS})?(?: в (?:корпусе|контексте|этой книге))?"
     rf"|(?:посмотреть|показать|найти) слова(?: ?/ ?| и )фразы из текста {_QUOTED_TITLE} в корпусе"
     r"|(?:(?:find|show|give|see|get)(?: me)? )?(?:usage examples|example sentences|"
     rf"examples(?: of (?:(?:the )?(?:usage|use) of )?{_EN_WORDS}| of word usage)?)"
     rf"{_EN_BOOK}(?: in (?:the corpus|context))?"),
    ("author_books",
     r"(?:(?:посмотреть|найти|показать|подобрать|вывести) )?(?:другие|остальные) "
     r"(?:книги|произведения) (?:этого автора|этой писательницы|того же автора|этого писателя|"
     rf"(?:автора )?{_NAME})(?: в (?:нашем )?корпусе)?"
     r"|(?:(?:find|show|see|list|look at)(?: me)? )?(?:other|more) books by "
     rf"(?:(?:the same|this) author|{_NAME})(?: in the corpus)?"),
    ("vocabulary",
     r"(?:(?:показать|найти|изучить|проанализировать|посмотреть|разобрать|вывести) )?"
     rf"(?:лексику|лексика|словарь|(?:самые частые|частотные|характерные|ключевые) слова){_RU_BOOK}"
     r"|(?:(?:show|list|analy[sz]e|explore|see) )?(?:the |this book's )?"
     rf"(?:vocabulary|(?:most frequent|key|distinctive) words){_EN_BOOK}"),
    ("readability",
     r"(?:(?:оценить|узнать|определить|проверить|посмотреть|показать) )?"
     rf"(?:сложность(?: чтения)?|читабельность|читаемость|уровень (?:чтения|сложности|cefr)){_RU_BOOK}"
     r"|(?:(?:estimate|check|assess|show|evaluate) )?(?:the |this book's )?"
     rf"(?:readability|reading level|reading difficulty){_EN_BOOK}"),
    ("about",
     r"(?:(?:рассказать|узнать|проверить|посмотреть),? )?о ч[её]м (?:эта )?книга"
     r"|(?:рассказать (?:подробнее )?(?:о книге|об этой книге)|"
     r"(?:найти|дать|показать|посмотреть) (?:аннотацию|описание|краткое содержание)(?: (?:этой )?книги)?)"
     r"|(?:tell me about|summari[sz]e|find a description of|what is) (?:this|the) book(?: about)?"),
    ("translate",
     r"перевести (?:их|(?:эти |выбранные )?слова(?: из (?:списка|книги|этой книги))?)(?: на русский(?: язык)?)?"
     rf"|(?:показать )?перевод {_RU_WORDS}|translate (?:them|{_EN_WORDS})(?: (?:in)?to russian)?"),
    ("level",
     rf"(?:(?:оценить|узнать|определить|проверить|показать) )?уров(?:ень|ни)(?: cefr)? {_RU_WORDS}(?: по cefr)?"
     rf"|(?:(?:check|estimate|show|assess) )?(?:the )?(?:cefr )?levels? (?:of|for) {_EN_WORDS}"),
    ("usage",
     r"(?:(?:проверить|посмотреть|узнать|показать|выяснить),? )?"
     rf"(?:(?:современное употребление|актуальность) {_RU_WORDS}|"
     r"(?:(?:какие из этих слов|как часто эти слова|эти слова) (?:активно |вс[её] ещ[её] )?"
     r"(?:используются|употребляются)|(?:используются|употребляются) ли эти слова)"
     r" (?:сейчас|сегодня|в современном английском(?: языке)?))"
     rf"|(?:(?:check|show|see) )?(?:current usage of {_EN_WORDS}|"
     r"which of these words are (?:still )?used (?:today|now))"),
)
_OFFERS = tuple((label, re.compile(pattern, re.I)) for label, pattern in _RULES)


def extract_offers(answer: str) -> list[str]:
    """Accept the entire trailing numbered block or nothing. Never renumber."""
    if not isinstance(answer, str) or not 1 <= len(answer) <= 65536:
        return []
    text = answer.replace("**", "").replace("__", "").replace("’", "'").strip("\r\n")
    text = re.sub(r"(?<!\w)([*_])([^\r\n*_]{1,240})\1(?!\w)", r"\2", text)
    prompts = list(_PROMPT.finditer(text))
    if not prompts or any(_MARKER.search(text, a.end(), b.start()) for a, b in zip(prompts, prompts[1:])):
        return []
    tail = text[prompts[-1].end():].strip()
    if not tail or len(tail) > 2400 or text.count("```") % 2 or text.count("~~~") % 2:
        return []
    markers = list(_MARKER.finditer(tail))
    if not 1 <= len(markers) <= 8 or markers[0].start():
        return []
    out = []
    for i, m in enumerate(markers):
        end = markers[i + 1].start() if i + 1 < len(markers) else len(tail)
        item = " ".join(tail[m.end():end].split()).rstrip(" .?!;…")
        if m[1] != str(i + 1) or not 1 <= len(item) <= 240:
            return []
        label = next((k for k, rule in _OFFERS if rule.fullmatch(item)), None)
        if not label:
            return []
        out.append(label)
    return out


_PG = r"PG[1-9][0-9]{0,8}"
_TITLE_ID = re.compile(rf"(.{{1,300}}) +\(({_PG})\)", re.I)
_FIELDS = {
    "title": {"название", "название книги", "книга", "title", "book", "book title"},
    "author": {"автор", "author"},
    "pg": {"id", "pg", "pg id", "pg_id", "id книги", "идентификатор", "gutenberg id",
           "project gutenberg id", "идентификатор pg"},
    "other": {"год рождения автора", "язык", "скачиваний", "скачивания", "загрузок", "загрузки",
              "год", "год публикации", "год издания", "дата публикации", "дата издания",
              "author birth year", "language", "downloads", "publication year", "year", "published"},
}
_FIELD = {label: kind for kind, labels in _FIELDS.items() for label in labels}
_VERTICAL = {("поле", "значение"), ("параметр", "значение"), ("характеристика", "значение"),
             ("field", "value"), ("property", "value"), ("", "")}


def _cells(line):
    if "|" not in line:
        return []
    return [s.strip().replace("**", "").replace("__", "") for s in line.strip().strip("|").split("|")]


def _table_id(header, rows, heading):
    labels = tuple(s.casefold() for s in header)
    if not rows or any(len(r) != len(labels) for r in rows):
        return None
    if labels in _VERTICAL:
        fields = [(k.casefold(), value) for k, value in rows]
        # _render_book_lookup places the sole edition in the heading of
        # an otherwise nameless two-column metadata table.
        if (labels == ("", "") and [k for k, _ in fields] == ["автор", "год публикации", "загрузок"]
                and heading.startswith("### ")):
            fields.append(("название", heading[4:]))
    elif len(rows) == 1:
        fields = list(zip(labels, rows[0]))
    else:
        return None
    record = {}
    for key, value in fields:
        kind = _FIELD.get(key)
        if not kind or kind in record or re.search(r"[\[\]<>]|https?://", value, re.I):
            return None
        if kind != "other":
            record[kind] = value
    title, author = record.get("title", ""), record.get("author", "")
    if not author or not any(c.isalpha() for c in author) or not title:
        return None
    m = _TITLE_ID.fullmatch(title)
    if m:
        title = m[1]
    if not any(c.isalpha() for c in title):
        return None
    pg = record.get("pg", m[2] if m else "")
    if re.fullmatch(_PG, pg, re.I):
        return pg.upper()
    return None


def legacy_book_id(answer: str) -> str | None:
    """Recover only a unique edition in a single-book metadata table."""
    if not isinstance(answer, str) or not 1 <= len(answer) <= 65536:
        return None
    ids = {s.upper() for s in re.findall(r"\bPG[0-9]+\b", answer, re.I)}
    if len(ids) != 1 or not re.fullmatch(_PG, next(iter(ids))):
        return None
    # A fenced table is quoted content. Only code styling of one ID is
    # allowed, never a command, hyperlink or free-standing PG number.
    if "```" in answer or "~~~" in answer:
        return None
    lines = re.sub(rf"`({_PG})`", r"\1", answer, flags=re.I).splitlines()
    found = []
    for i in range(1, len(lines) - 1):
        if "-" not in lines[i] or "|" not in lines[i]:
            continue
        divider = _cells(lines[i])
        if not 2 <= len(divider) <= 12 or not all(re.fullmatch(r":?-{2,}:?", x) for x in divider):
            continue
        header = _cells(lines[i-1])
        if len(header) != len(divider) or lines[i-1].startswith(("    ", "\t")):
            continue
        rows = []
        for j in range(i + 1, min(i + 14, len(lines))):
            if "|" not in lines[j]:
                break
            rows.append(_cells(lines[j]))
        heading = lines[i-2].strip() if i >= 2 else ""
        if not heading and i >= 3:
            heading = lines[i-3].strip()
        pg = _table_id(header, rows, heading)
        if pg in ids:
            found.append(pg)
    return found[0] if len(found) == 1 else None
