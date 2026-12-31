"""A small, edition-specific sample of English text from the local PG corpus."""
from __future__ import annotations

import re
from collections import Counter

from scripts.v2._types import Coverage, ToolResult
from scripts.v2.budget import check_deadline
from scripts.v2.lexeme import WORD

_TOOL = "book_opening"
_PG = re.compile(r"PG[1-9][0-9]{0,8}")
_READ_BYTES = 128 * 1024
_MAX_OPENING = 5200


def book_meta(pg_id: str) -> dict | None:
    """Look up a single literal id, without opening a text or guessing by title."""
    if not isinstance(pg_id, str) or not _PG.fullmatch(pg_id):
        return None
    from scripts import rag_tools as rt

    try:
        check_deadline()
        frame = rt._metadata_df()
        match = frame.loc[frame["id"] == pg_id]
        if len(match) != 1 or not rt._lang_mask(match, "en").iloc[0]:
            return None
        row = match.iloc[0]
        title, author = row["title"], row["author"]
        if (str(row.get("user_uploaded", False)).casefold() in {"true", "1", "1.0", "yes"}
                or not all(isinstance(s, str) and s.strip() for s in (title, author))):
            return None
        return {"pg_id": pg_id, "title": title.strip(), "author": author.strip()}
    except TimeoutError:
        raise
    except (AttributeError, KeyError, OSError, TypeError, ValueError):
        return None


_START = re.compile(r"\*{3}\s*START OF (?:THE|THIS) PROJECT GUTENBERG\b.{0,512}?\*{3}", re.I | re.S)
_END = re.compile(r"(?:\*{3}\s*|^[ \t]*)END OF (?:THE |THIS )?PROJECT GUTENBERG\b"
                  r"|^\*{3}\s*START: FULL LICENSE\b", re.I | re.M)
# Distinguish a real first chapter from a run of chapter titles in the contents.
# Some editions have the first chapter heading inside an illustration caption.
_SECTION = re.compile(
    r"^[ \t_]*(?:(?:chapter|part|book|letter|act|section)[ \t.]+"
    r"(?P<number>[ivxlcdm]+|\d+|one|two|first|second)\b(?:[.: —-]{1,4}[^\n]{1,95})?|"
    r"(?P<heading>first act|prologue|i))[\t _.\]:-]*$", re.I | re.M)
_FRONT = re.compile(r"^[ \t_]*(?:the )?(?:preface|foreword|introduction|table of contents|contents|"
                    r"list of illustrations|illustrations|dramatis personae)[ ._]*$", re.I | re.M)
_CAPTION = re.compile(r"\[(?:illustration|footnote|transcriber[’']s note)\b[^\]]{0,2048}\]+", re.I)
_CREDIT = re.compile(r"project gutenberg|distributed proofread|www\.|https?://|all rights reserved|"
                     r"^(?:(?:e-?text )?(?:produced|prepared|transcribed|digitized|printed) by |"
                     r"copyright\b|release date:|author:|title:|language:|transcriber[’']s note)", re.I)
_CANDIDATE = re.compile(r"(?<![\w’'-])[a-z]{4,15}(?![\w’'-])")
_STOP = frozenset("""
    about above after again against almost already also although always among another
    anything around away back because before being between both cannot could down either
    enough even ever every everything first from give going good great have having here
    himself herself however into itself just know like made make many might more most much
    must never nothing once only other over quite rather really said should some something
    little myself replied answered been course since happened three five till indeed next
    upon anywhere several theirs twenty people across thus yours
    still such than that their them themselves then there these they thing things think this
    those though through time under until very well were what when where whether which while
    will with without would your yourself
""".split())


def _paragraphs(text):
    for raw in re.split(r"\n[ \t]*\n", _CAPTION.sub("\n\n", text)):
        paragraph = " ".join(raw.split())
        if (paragraph and not paragraph.isupper() and not _CREDIT.search(paragraph)
                and not _FRONT.fullmatch(paragraph) and not _SECTION.fullmatch(paragraph)):
            yield paragraph


def _prose(p):
    return (len(WORD.findall(p)) >= 4 and re.search(r"[.!?]", p)
            and not re.search(r"\.{3}\s*\d+$", p) and not p.endswith("]")
            and not re.match(r"(?:[IVXLCDM]+|[0-9]+)\.\s", p))


def _opening(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    if marker := _START.search(text):
        text = text[marker.end():]
    if footer := _END.search(text):
        text = text[:footer.start()]
    sections = list(_SECTION.finditer(text))
    for i, section in enumerate(sections):
        if section["number"] and section["number"].lower() not in {"1", "i", "one", "first"}:
            continue
        if section["heading"] and section["heading"].lower() == "i" and section.start() > 1:
            if text[section.start() - 2:section.start()] != "\n\n":
                continue
        end = sections[i + 1].start() if i + 1 < len(sections) else len(text)
        if any(_prose(p) for p in _paragraphs(text[section.end():end])):
            text = text[section.end():]
            break
    else:
        # A work without numbered sections may still have an illustration list.
        fronts = list(_FRONT.finditer(text))
        if fronts:
            last = fronts[-1]
            if re.search(r"preface|foreword|introduction", last[0], re.I):
                return ""
            text = text[last.end():]
    parts, length = [], 0
    for p in _paragraphs(text):
        if not parts and not _prose(p):
            continue
        parts.append(p)
        length += len(p) + 2
        if length > _MAX_OPENING:
            break
    opening = "\n\n".join(parts)
    if len(opening) <= _MAX_OPENING:
        return opening
    # Never manufacture a full stop for an incomplete final sentence.
    cut = opening[:_MAX_OPENING]
    boundaries = list(_END_SENTENCE.finditer(cut))
    for boundary in reversed(boundaries):
        if boundary.end() <= _MAX_OPENING * 0.8:
            break
        candidate = cut[:boundary.end()]
        if boundary.end() < len(cut) and not _ABBREVIATION.search(candidate) and not re.search(r"\n[A-Z]+\.$", candidate):
            return candidate
    return cut.rpartition(" ")[0].rstrip()


_END_SENTENCE = re.compile(r"""[.!?]+["'”’]*(?=\s|$)""")
_ABBREVIATION = re.compile(r"\b(?:Mr|Mrs|Ms|Dr|Prof|Rev|Capt|Col|Lieut|Gen|St|Jr|Sr|Hon|[A-Z])\.$")


def _sentences(opening):
    for paragraph in opening.split("\n\n"):
        start = 0
        for end in _END_SENTENCE.finditer(paragraph):
            sentence = paragraph[start:end.end()].strip()
            if _ABBREVIATION.search(sentence):
                continue
            start = end.end()
            # Return only contiguous text from the excerpt. An opening or
            # closing speech mark can belong to a longer multi-sentence quote.
            if sum(sentence.count(c) for c in '"“”') == 1:
                sentence = sentence.strip('"“”')
            if (22 <= len(sentence) <= 200 and re.match(r'["“]?[A-Z]', sentence)
                    and not re.search(r"[_\[\]*\ufffd]|\.\s*\.", sentence)
                    and sentence.count('"') % 2 == 0 and sentence.count("“") == sentence.count("”")
                    and 4 <= len(WORD.findall(sentence)) <= 36):
                yield sentence


def _examples(opening):
    """Prefer reusable content words in short sentences, with stable source-order ties."""
    counts = Counter(w.lower() for w in WORD.findall(opening))
    choices = []
    for index, sentence in enumerate(dict.fromkeys(_sentences(opening))):
        for word in _CANDIDATE.findall(sentence):
            if word in _STOP:
                continue
            score = 3 * min(3, counts[word]) - abs(len(word) - 7) - abs(len(sentence) - 95) // 22
            choices.append((score, index, word, sentence))
    chosen, words = {}, set()
    for _, index, word, sentence in sorted(choices, key=lambda item: -item[0]):
        if index not in chosen and word not in words:
            chosen[index] = {"word": word, "sentence": sentence}
            words.add(word)
            if len(chosen) == 3:
                break
    return [chosen[i] for i in sorted(chosen)]


def book_opening(pg_id: str, **kwargs) -> ToolResult:
    """Read only a bounded prefix of the exact local edition. No external fallback."""
    if not isinstance(pg_id, str) or not _PG.fullmatch(pg_id):
        return ToolResult.fail(_TOOL, "invalid_args", "Expected an exact PG edition ID.")
    query = {"pg_id": pg_id}
    meta = book_meta(pg_id)
    if not meta:
        return ToolResult.fail(_TOOL, "not_found", "No verified English edition.", query=query)
    from scripts import rag_tools as rt

    path = rt.RAW_DIR / (pg_id.lower() + ".txt")
    try:
        check_deadline()
        if path.is_symlink() or not path.is_file():
            return ToolResult.fail(_TOOL, "not_found", "No local text for this edition.", query=query)
        with path.open("rb") as stream:
            raw = stream.read(_READ_BYTES)
    except TimeoutError:
        raise
    except OSError:
        return ToolResult.fail(_TOOL, "not_found", "Could not read the local text.", query=query)
    opening = _opening(raw.decode("utf-8-sig", errors="replace"))
    check_deadline()
    if not opening:
        return ToolResult.fail(_TOOL, "not_found", "No reliable opening in the sample.", query=query)
    return ToolResult.success(_TOOL, {**meta, "opening": opening, "examples": _examples(opening)},
                              query=query, coverage=Coverage(books_matched=1, books_total=1))
