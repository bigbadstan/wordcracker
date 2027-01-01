"""Where the requested authors come from.

A ranking without the requested country answers a different question and looks
right, so an origin is either resolved here or reported as unresolved. It is
never dropped (QA 3.0.6, WC-06).
"""
from __future__ import annotations

import re
from typing import NamedTuple

# code: (Russian adjective stems, Russian noun stems, English adjectives, English names)
_COUNTRIES = {
    "RU": ("русск|российск|советск", "росси|ссср", "russian|soviet", "russia"),
    "GB": ("английск|британск", "англи|великобритани|британи", "english|british",
           "england|great britain|britain|uk|united kingdom"),
    "US": ("американск", "сша|америк", "american", "usa|us|united states|america"),
    "FR": ("французск", "франци", "french", "france"),
    "DE": ("немецк|германск", "германи", "german", "germany"),
    "IT": ("итальянск", "итали", "italian", "italy"),
    "ES": ("испанск", "испани", "spanish", "spain"),
    "IE": ("ирландск", "ирланди", "irish", "ireland"),
    "PL": ("польск", "польш", "polish", "poland"),
    "AT": ("австрийск", "австри", "austrian", "austria"),
    "AU": ("австралийск", "австрали", "australian", "australia"),
    "CA": ("канадск", "канад", "canadian", "canada"),
    "NO": ("норвежск", "норвеги", "norwegian", "norway"),
    "SE": ("шведск", "швеци", "swedish", "sweden"),
    "DK": ("датск", "дани", "danish", "denmark"),
    "NL": ("голландск|нидерландск", "голланди|нидерланд", "dutch", "netherlands|holland"),
    "FI": ("финск", "финлянди", "finnish", "finland"),
    "CZ": ("чешск", "чехи", "czech", "czechia|czech republic"),
    "HU": ("венгерск", "венгри", "hungarian", "hungary"),
    "GR": ("греческ", "греци", "greek", "greece"),
    "PT": ("португальск", "португали", "portuguese", "portugal"),
    "BE": ("бельгийск", "бельги", "belgian", "belgium"),
    "CH": ("швейцарск", "швейцари", "swiss", "switzerland"),
    "RO": ("румынск", "румыни", "romanian", "romania"),
    "RS": ("сербск", "серби", "serbian", "serbia"),
    "BG": ("болгарск", "болгари", "bulgarian", "bulgaria"),
    "TR": ("турецк", "турци", "turkish", "turkey"),
    "UA": ("украинск", "украин", "ukrainian", "ukraine"),
    "IL": ("израильск", "израил", "israeli", "israel"),
    "JP": ("японск", "япони", "japanese", "japan"),
    "CN": ("китайск", "кита", "chinese", "china"),
    "IN": ("индийск", "инди", "indian", "india"),
    "BR": ("бразильск", "бразили", "brazilian", "brazil"),
    "MX": ("мексиканск", "мексик", "mexican", "mexico"),
}


def _any(column: int) -> str:
    return "|".join(row[column] for row in _COUNTRIES.values())


# The corpus marks the United Kingdom as a whole.
_PARTS = r"(?:шотландск|валлийск|уэльск)\w+|scottish|scots|welsh"
_ADJ = rf"(?:(?:{_any(0)})\w*|{_any(2)}|{_PARTS})"
_NOUN = rf"(?:(?:{_any(1)})[аяыиеуюйь]{{0,2}}|{_any(3)})"
_WHO = (r"(?:автор(?:ы|ов|ами?|ах)?|писател(?:и|ей|ями?|ях)|поэт(?:ы|ов)|прозаик(?:и|ов)|романист(?:ы|ов)|"
        r"драматург(?:и|ов)|классик(?:и|ов)|authors?|writers?|novelists?|poets?|playwrights?)")
_NOT = r"(?P<no>\b(?:кроме|не|без|исключая|except|excluding|not|non)[\s-]+(?:by\s+)?)?"
_BY_ADJ = re.compile(
    rf"{_NOT}\b(?:(?P<first>{_ADJ})\s*(?:,|и|или|and|or)\s*)?(?P<adj>{_ADJ})\s+"
    rf"(?:(?!(?:книг|роман|произведен|books?|novels?)\w*\b|и\b|или\b|and\b|or\b)\w+\s+)?{_WHO}\b", re.I)
_BY_PLACE = re.compile(
    rf"\b(?:{_WHO}|книг\w*|books?)\s+(?P<no>не\s+|not\s+)?(?:родом\s+)?(?:из|from)\s+(?:the\s+)?(?P<noun>{_NOUN})\b|"
    rf"\b{_WHO}\s+(?P<gen>(?:{_any(1)})[аяыиеуюйь]{{0,2}})\b", re.I)
# Case matters: «авторов из списка» is not a place.
_UNKNOWN_PLACE = re.compile(
    rf"\b(?i:{_WHO})\s+(?:не\s+|not\s+)?(?:родом\s+)?(?:из|from)\s+(?:the\s+)?"
    r"(?P<place>(?!Средневеков|Возрожд|Ренессанс|Викториан)[А-ЯЁA-Z][\w-]+(?:\s+[А-ЯЁA-Z][\w-]+)?)"
    r"(?!\s+(?:эпох|период|век|era\b|period\b|age\b|times\b|century\b))")
_TOPIC = re.compile(r"\b(?:о|об|про|about)\s+$", re.I)


class Origin(NamedTuple):
    country: str | None
    unresolved: str | None = None  # The user's words when no filter can express them.


def _code(word: str, columns) -> str | None:
    for code, row in _COUNTRIES.items():
        for column in columns:
            tail = (r"\w*", r"[аяыиеуюйь]{0,2}", "", "")[column]
            if re.fullmatch(rf"(?:{row[column]}){tail}", word, re.I):
                return code
    return None


def author_origin(text: str) -> Origin | None:
    """None when the request says nothing about the authors' origin."""
    for m in _BY_ADJ.finditer(text):
        if _TOPIC.search(text[:m.start()]):
            continue
        code = _code(m["adj"], (0, 2))
        first = _code(m["first"], (0, 2)) if m["first"] else code
        if m["no"] or code is None or first != code:
            return Origin(None, m[0].strip())
        return Origin(code)
    for m in _BY_PLACE.finditer(text):
        if _TOPIC.search(text[:m.start()]):
            continue
        if m["no"]:
            return Origin(None, m[0].strip())
        return Origin(_code(m["noun"] or m["gen"], (1, 3)))
    m = _UNKNOWN_PLACE.search(text)
    if m and not _TOPIC.search(text[:m.start()]):
        return Origin(None, m[0].strip())
    return None


_MENTION = re.compile(rf"\b(?:(?P<adj>{_any(0)})\w*|(?P<en>{_any(2)}|{_any(3)})|"
                      rf"(?P<noun>{_any(1)})[аяыиеуюйь]{{0,2}}|(?P<iso>GB|RU|FR|DE))\b", re.I)


def mentioned_countries(text: str) -> list[str]:
    """Distinct countries named anywhere, in the order of the request."""
    found = []
    for m in _MENTION.finditer(text):
        code = (m["iso"] or "").upper() or _code(m[0], (0, 1, 2, 3))
        if code and code not in found:
            found.append(code)
    return found
