"""The period scan must retain the original per-line token semantics."""
from collections import Counter
from unittest.mock import patch

import pandas as pd
import pytest

from scripts import rag_tools as rt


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
