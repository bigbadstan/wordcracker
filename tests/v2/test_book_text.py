"""Offline checks of edition binding, bounded sampling and literal examples."""
import io
from pathlib import Path
import re

import pandas as pd
import pytest

from scripts import rag_tools as rt
from scripts.v2 import book_text
from scripts.v2.book_text import book_meta, book_opening

META = {"pg_id": "PG123", "title": "The Orchard", "author": "Rowan, E."}
BODY = ("When Mr. Field entered the orchard, the lanterns were swinging in the wind.\n\n"
        "A startled blackbird rose from the branches beside the wooden gate.\n\n"
        "The gardener carefully lifted a weathered key from the broken lock.")


@pytest.fixture
def edition(tmp_path, monkeypatch):
    frame = pd.DataFrame([
        {"id": "U123", "language": "en", "title": "Private", "author": "Other", "user_uploaded": True},
        {"id": "PG123", "language": "['eng']", "title": META["title"], "author": META["author"]},
        {"id": "PG987", "language": "fr", "title": "Other edition", "author": META["author"]},
    ])
    monkeypatch.setattr(rt, "_metadata_df", lambda: frame)
    monkeypatch.setattr(rt, "RAW_DIR", tmp_path)
    return tmp_path / "pg123.txt"


@pytest.mark.parametrize("value", [True, 123, None, [], "123", "pg123", "PG0", "PG0123", "PG1234567890",
                                   "PG１２３", "PG123\n", " PG123", "PG123.txt", "U123", "PG../u123"])
def test_invalid_ids_do_not_touch_the_catalogue_or_echo_paths(monkeypatch, value):
    monkeypatch.setattr(rt, "_metadata_df", lambda: pytest.fail("invalid id reached metadata"))
    assert book_meta(value) is None
    result = book_opening(value)
    assert not result.ok and result.error.type == "invalid_args" and result.query == {}


def test_metadata_is_independent_of_availability_and_uses_normalised_language(edition):
    assert book_meta("PG123") == META
    assert not book_opening("PG123").ok
    for pg in ("PG987", "PG321"):
        edition.with_name(pg.lower() + ".txt").write_text(BODY, encoding="utf-8")
        assert book_meta(pg) is None and not book_opening(pg).ok
    edition.write_text(BODY, encoding="utf-8")
    assert book_opening("PG123").ok


@pytest.mark.parametrize("defect", ["duplicate", "author", "title", "language", "upload"])
def test_conflicting_or_incomplete_metadata_fails_closed(edition, monkeypatch, defect):
    frame = rt._metadata_df()
    if defect == "duplicate":
        frame = pd.concat([frame, frame.iloc[[1]]])
    elif defect == "upload":
        frame.loc[1, "user_uploaded"] = True
    else:
        frame.loc[1, defect] = None
    monkeypatch.setattr(rt, "_metadata_df", lambda: frame)
    edition.write_text(BODY, encoding="utf-8")
    assert book_meta("PG123") is None
    assert book_opening("PG123").error.type == "not_found"


@pytest.mark.parametrize("front", [
    "A title page with a date in it.\n\nLIST OF ILLUSTRATIONS\n\nTHE GARDENER’S KEY\n\nI",
    "Contents\n\nCHAPTER I.\nCHAPTER II.\n\nTHE PREFACE\n\nA review of the early editions.\n\nCHAPTER I.",
    "Contents\n\nLetter 1\nLetter 2\nChapter 1\n\nLetter 1",
    "THE SCENES OF THE PLAY\n\nACT I. An orchard.\n\nACT II. A cellar.\n\nFIRST ACT\n\nSCENE",
    "I. An orchard\nII. A cellar\n\nI. THE ORCHARD\n\nI.",
    "PREFACE.\n\n" + "These early editions have an editor's note.\n\n" * 900 +
    "[Illustration: THE ORCHARD\n\nChapter I.]",
    "CHAPTER ONE: The Orchard",
], ids=["list", "preface", "letter", "play", "collection", "illustrated", "titled"])
def test_opens_the_story_not_the_front_matter_or_footer(edition, front):
    prefix = ("\ufeffThe Project Gutenberg eBook with the license and notices.\n"
              "***START OF THIS PROJECT GUTENBERG EBOOK THE ORCHARD***\n"
              "E-text prepared by volunteers at the Distributed Proofreading project.\n\n")
    end = "\n\n*** END OF THE PROJECT GUTENBERG EBOOK ***\n\nYou may download more books for free."
    source = (prefix + front + "\n\n" + BODY + end).replace("\n", "\r\n")
    edition.write_bytes(source.encode("utf-8"))
    result = book_opening("PG123")
    assert result.ok and result.tool == "book_opening" and result.query == {"pg_id": "PG123"}
    assert result.data == {**META, "opening": BODY, "examples": result.data["examples"]}
    assert result.coverage.books_matched == 1
    assert len(result.data["examples"]) == 3


def test_three_distinct_examples_are_verbatim_whole_sentences_in_source_order(edition):
    source = BODY.replace("orchard, the", "orchard,\n  the").replace(
        "A startled", "[Illustration:\n\nThe missing key.]\n\nA startled")
    edition.write_text(source + "\n\n" + source, encoding="utf-8")
    result = book_opening("PG123")
    assert result.data == book_opening("PG123").data
    examples = result.data["examples"]
    assert len({e["word"] for e in examples}) == 3
    assert [e["sentence"] for e in examples] == BODY.split("\n\n")
    for e in examples:
        assert e["sentence"] in " ".join(source.split()) and e["sentence"] in result.data["opening"]
        assert re.fullmatch("[a-z]+", e["word"])
        assert re.search(r"\b" + re.escape(e["word"]) + r"\b", e["sentence"])
        assert e["word"] not in {"the", "when", "were", "from", "field"}


def test_no_invented_quotes_when_only_one_sentence_is_available(edition):
    sentence = "The travellers watched a distant thunderstorm across the narrow valley."
    edition.write_text(sentence, encoding="utf-8")
    data = book_opening("PG123").data
    assert data["opening"] == sentence
    assert [e["sentence"] for e in data["examples"]] == [sentence]


def test_fixed_byte_and_opening_limits_cannot_be_overridden_by_tool_arguments(edition, monkeypatch):
    edition.touch()
    reads = []

    class Source(io.BytesIO):
        def read(self, size=-1):
            reads.append(size)
            return super().read(size)

    def opened(path, mode):
        assert path == edition and mode == "rb"
        return Source(((BODY + "\n\n") * 1500 + "NEVER REACHED").encode())

    monkeypatch.setattr(Path, "open", opened)
    result = book_opening("PG123", path="u123.txt", sample_chars=10**9)
    assert reads == [128 * 1024]
    assert result.ok and result.query == {"pg_id": "PG123"}
    assert 4500 <= len(result.data["opening"]) <= 5200
    assert result.data["opening"].endswith(".") and "NEVER REACHED" not in result.data["opening"]


def test_no_following_upload_symlinks_or_reading_past_the_prefix(edition, monkeypatch):
    edition.write_text(" " * book_text._READ_BYTES + BODY, encoding="utf-8")
    assert not book_opening("PG123").ok
    edition.write_text(BODY, encoding="utf-8")
    monkeypatch.setattr(Path, "is_symlink", lambda self: True)
    assert not book_opening("PG123").ok


@pytest.mark.parametrize("text", ["", "Contents\n\nCHAPTER I.\nCHAPTER II.",
                                  "PREFACE.\n\nThis edition was prepared by an editor.",
                                  "*** START OF THE PROJECT GUTENBERG EBOOK ***\n\nAll rights reserved."])
def test_no_claims_if_only_boilerplate_is_available(edition, text):
    edition.write_text(text, encoding="utf-8")
    result = book_opening("PG123")
    assert not result.ok and result.error.type == "not_found"
    assert result.query == {"pg_id": "PG123"} and result.data is None


def test_do_not_quote_numbered_contents_or_the_licence_within_the_last_line(edition):
    source = ("*** START OF THE PROJECT GUTENBERG EBOOK ***\n\n"
              "Contents\n\nI. The many letters from the garden\nII. A traveller returns\n\n"
              + BODY + "***END OF THIS PROJECT GUTENBERG EBOOK***\n\n"
              "This licence should not be used for examples.")
    edition.write_text(source, encoding="utf-8")
    assert book_opening("PG123").data["opening"] == BODY


def test_text_ending_mid_sentence_does_not_yield_a_made_up_completion(edition):
    tail = "They wondered how the ancient orchard could ever"
    edition.write_text(BODY + "\n\n" + tail, encoding="utf-8")
    result = book_opening("PG123")
    assert result.data["opening"].endswith(tail)
    assert all(tail not in row["sentence"] for row in result.data["examples"])


def test_missing_metadata_and_io_errors_do_not_emit_local_paths(edition, monkeypatch):
    def failed(*args):
        raise OSError("private file /workspace/raw_text/example")

    edition.write_text(BODY, encoding="utf-8")
    monkeypatch.setattr(Path, "open", failed)
    result = book_opening("PG123")
    assert not result.ok and "/workspace" not in result.error.message
    monkeypatch.setattr(rt, "_metadata_df", failed)
    assert book_meta("PG123") is None and not book_opening("PG123").ok
