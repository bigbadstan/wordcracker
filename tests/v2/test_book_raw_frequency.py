"""Synthetic single-book counts. No corpus, POS model or network required."""
import pandas as pd
import pytest

from scripts import rag_tools
from scripts.v2.tools.books.top_ngrams_book import top_ngrams_by_book


@pytest.fixture
def book(tmp_path, monkeypatch):
    path = tmp_path / "PG10.txt"
    monkeypatch.setattr(rag_tools, "_tokens_path", lambda pg_id: tmp_path / f"{pg_id}.txt")
    monkeypatch.setattr(rag_tools, "_metadata_df",
                        lambda: pd.DataFrame([{"id": "PG10", "title": "Test"}]))
    path.write_text("cat\nCat\nDOG\nthe\nTHE\nThe\n" + "!!!\n123\n" * 5,
                    encoding="utf-8")
    return path


def test_single_word_reports_whole_book_leader_and_preserves_filtered_counts(book):
    data = top_ngrams_by_book("PG10", top=1).data
    assert data["top"] == [{"ngram": "cat", "count": 2}]
    assert data["total_ngrams"] == 3
    assert data["book_tokens"] == 16
    assert data["unfiltered_top_one"] == {"ngram": "the", "count": 3}


@pytest.mark.parametrize("word", ["a", "I", "the"])
def test_only_stopwords_still_have_a_raw_leader(book, word):
    book.write_text(f"{word}\n{word}\n", encoding="utf-8")
    data = rag_tools.top_ngrams_by_book("PG10", top=1)
    assert data["top"] == []
    assert data["unfiltered_top_one"] == {"ngram": word.lower(), "count": 2}


def test_empty_or_invalid_input_has_no_fabricated_leader(book):
    book.write_text("\n...\n123\n", encoding="utf-8")
    data = rag_tools.top_ngrams_by_book("PG10", top=1)
    assert data["top"] == []
    assert "unfiltered_top_one" not in data


@pytest.mark.parametrize("kwargs", [{}, {"top": 1, "n": 2}, {"top": 1, "n": 3},
                                   {"top": 1, "pos_filter": ["NOUN"]}])
def test_other_book_queries_keep_existing_shape(book, monkeypatch, kwargs):
    monkeypatch.setattr(rag_tools, "_spacy_pos_tags", lambda heads: {"cat": "NOUN"})
    data = rag_tools.top_ngrams_by_book("PG10", **kwargs)
    assert set(data) == {"pg_id", "title", "n", "pos_filter",
                         "book_tokens", "total_ngrams", "top"}
