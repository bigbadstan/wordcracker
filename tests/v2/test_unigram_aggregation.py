"""The period scan must retain the original per-line token semantics."""
from collections import Counter
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import pytest

from scripts import rag_tools as rt
from scripts.v2.budget import tool_deadline


def _reference(paths, pos_filter, top):
    """Serial text-file reference, including first-occurrence tie breaking."""
    counts = Counter()
    used = 0
    for path in paths:
        if not path.exists():
            continue
        used += 1
        with path.open(encoding="utf-8") as source:
            for line in source:
                token = line.strip().lower()
                if len(token) >= 2 and any(c.isalpha() for c in token) and token not in rt.STOPWORDS:
                    counts[token] += 1
    if pos_filter:
        pairs = [(k, c) for k, c in counts.most_common(top * 5)
                 if _tag(k.split(" ", 1)[0]) in pos_filter][:top]
    else:
        pairs = counts.most_common(top)
    return {
        "author_regex": ".*", "n": 1, "pos_filter": pos_filter,
        "books_used": used, "books_matched": len(paths), "books_capped": False,
        "max_books": 6000, "total_ngrams": sum(counts.values()),
        "top": [{"ngram": word, "count": value} for word, value in pairs],
    }


def _tag(word):
    return "NOUN" if len(word) % 2 else "VERB"


@pytest.mark.parametrize("size", [1, 2, 3, 16, 17, 33])
@pytest.mark.parametrize("pos_filter", [None, ["NOUN"]])
def test_same_order_counts_and_coverage_as_streaming_text(tmp_path, monkeypatch, size, pos_filter):
    ids = [f"PG{i}" for i in range(size)]
    paths = [tmp_path / pg for pg in ids]
    for i, path in enumerate(paths):
        if i == 0:  # one missing
            continue
        if i == 1:  # empty, but still a used book
            path.write_bytes(b"")
            continue
        # Case and surrounding whitespace merge. Internal whitespace and
        # non-ASCII line separators belong to one token. No terminal newline.
        tokens = ["Zulu", "alpha", " the ", "123", "x", "", "O'Neil", "co-op",
                  "alpha ", " zulu", "Y\u2028Z", "two words", "foo\tbar", "Йод",
                  "İ", "БЕРЕГ", "ΣΣ", "ß", "ab2", "omega" + str(i)]
        delimiter = ["\r\n", "\r", "\n"][i % 3]
        path.write_bytes(delimiter.join(tokens).encode())
    monkeypatch.setattr(rt, "_select_books", lambda *a, **k: pd.DataFrame({"id": ids}))
    monkeypatch.setattr(rt, "_tokens_path", lambda pg: tmp_path / pg)
    monkeypatch.setattr(rt, "_spacy_pos_tags", lambda words: {w: _tag(w) for w in words})
    actual = rt.top_ngrams_by_author(".*", n=1, top=20, pos_filter=pos_filter)
    assert actual == _reference(paths, pos_filter, 20)


def test_repeated_unigrams_are_filtered_once_per_distinct_spelling(tmp_path, monkeypatch):
    path = tmp_path / "PG1"
    path.write_bytes(b"river\nstorm\nthe\n" * 5000)
    monkeypatch.setattr(rt, "_tokens_path", lambda pg: path)
    monkeypatch.setattr(rt, "_select_books", lambda *a, **k: pd.DataFrame({"id": ["PG1"]}))
    with patch.object(rt, "_is_clean_token", wraps=rt._is_clean_token) as check:
        result = rt.top_ngrams_by_author(".*", n=1)
    assert result["total_ngrams"] == 10000
    assert check.call_count <= 4


def test_first_seen_ties_survive_parallel_reads_and_a_batch_boundary(tmp_path, monkeypatch):
    (tmp_path / "first").write_bytes(b"Zulu\r\ncanyon\nAlpha\nstorm")
    (tmp_path / "middle").write_bytes(b"the\n123\n")
    (tmp_path / "last").write_bytes(b" STORM \nalpha\n ZULU\nCANYON")
    monkeypatch.setattr(rt, "_tokens_path", lambda pg: tmp_path / pg)
    counts, used, total = rt._scan_unigrams(["first"] + ["middle"] * 511 + ["last"])
    assert counts.most_common() == [("zulu", 2), ("canyon", 2), ("alpha", 2), ("storm", 2)]
    assert (used, total) == (513, 8)


def test_large_book_splits_inside_utf8_and_between_crlf(tmp_path, monkeypatch):
    block = 2 * 1024 * 1024
    filler = (b"0" * 255 + b"\n") * (block // 256 - 1)
    first = filler + b" " * 252 + b"caf\xc3"
    second = b"\xa9\r\n" + filler + b" " * 247 + b"storm\r"
    assert len(first) == len(second) == block
    (tmp_path / "large").write_bytes(first + second + b"\nanchor\nSTORM")
    monkeypatch.setattr(rt, "_tokens_path", lambda pg: tmp_path / pg)
    counts, used, total = rt._scan_unigrams(["large"] + ["missing"] * 16)
    assert list(counts.items()) == [("café", 1), ("storm", 2), ("anchor", 1)]
    assert (used, total) == (1, 4)


def test_truncated_utf8_cannot_be_completed_by_the_next_book(tmp_path, monkeypatch):
    (tmp_path / "left").write_bytes(b"caf\xc3")
    (tmp_path / "right").write_bytes(b"\xa9\nstorm")
    monkeypatch.setattr(rt, "_tokens_path", lambda pg: tmp_path / pg)
    with pytest.raises(UnicodeDecodeError):
        rt._scan_unigrams(["left", "right"] + ["missing"] * 16)


@pytest.mark.parametrize("cancel", [True, False])
def test_threaded_scan_stops_before_next_batch_on_deadline(tmp_path, monkeypatch, cancel):
    started, cancelled = Event(), Event()
    budget = SimpleNamespace(cancel_event=cancelled, remaining_s=lambda: 0 if started.is_set() else 30)
    opened = []

    def path(pg):
        opened.append(pg)
        if cancel:
            cancelled.set()
        started.set()
        return tmp_path / pg

    monkeypatch.setattr(rt, "_tokens_path", path)
    with pytest.raises(TimeoutError, match="cancelled" if cancel else "deadline"), tool_deadline(budget, 30):
        rt._scan_unigrams([f"PG{i}" for i in range(33)])
        pytest.fail("an interrupted scan returned partial counts")
    assert 1 <= len(opened) <= 16
