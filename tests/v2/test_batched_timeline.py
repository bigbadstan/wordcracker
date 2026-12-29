"""Exact historical counts, date coverage and cooperative cancellation."""
from collections import Counter
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import pytest

from scripts import rag_tools as rt
from scripts.v2.budget import tool_deadline
from scripts.v2.table_extract import extract_tables
from scripts.v2.tools.words.timeline import word_freq_timelines


@pytest.fixture
def catalogue(tmp_path, monkeypatch):
    def install(records):
        metadata = []
        paths = []
        for pg, birth, pub, lang, content in records:
            metadata.append(dict(id=pg, authoryearofbirth=birth, pub_year=pub, language=lang))
            path = tmp_path / f"{pg}_counts.txt"
            if content is not None:
                path.write_bytes(content.encode("utf-8"))
            paths.append(path)
        monkeypatch.setattr(rt, "SPGC_COUNTS_DIR", tmp_path / "not-in-base")
        monkeypatch.setattr(rt, "USER_COUNTS_DIR", tmp_path)
        monkeypatch.setattr(rt, "_metadata_df", lambda: pd.DataFrame(metadata))
        return paths
    return install


def test_one_pass_clips_scope_preserves_duplicates_and_never_fills_gaps(catalogue):
    paths = catalogue([
        ("PG1", 1700, 1802, "en", "sea\t1\r\nboat\t2\r\nsea\t2\r\nseaweed\t3"),
        ("PG2", 1774, None, "['en']", "boat\t2\ncafé\t3\n"),
        ("U3", 1779, None, "en", "oar\t12"),
        ("PG4", 1780, None, "en", "sea\t7"),
        ("PG5", 1800, None, "en", "fog\t2"),
        ("PG6", 1802, None, "en", "boat\t3"),
        ("PG7", 1808, None, "en", "boat\t5"),
        ("PG8", 1806, None, "en", None),
        ("PG9", 1806, None, "en", "\r\n"),
        ("PG10", 1809, None, "en", "sea\t1000"),
        ("PG11", 1774, None, "fr", "sea\t1000"),
        ("PG12", None, None, "en", "sea\t1000"),
        ("PG13", 1770, None, "en", "sea\t1000"),
    ])
    terms = ["Sea", "boat", "café", "sea", "ice"]
    read = Path.read_bytes
    with patch.object(Path, "read_bytes", autospec=True, side_effect=read) as opened:
        result = word_freq_timelines(terms, bucket_years=10, year_from=1802, year_to=1838)
    assert result.ok
    assert Counter(c.args[0] for c in opened.call_args_list) == Counter(paths[:9])
    data = result.data
    assert data["words"] == [s["word"] for s in data["timelines"]] == terms
    assert data["books_matched"] == 9 and data["books_missing"] == 2
    assert data["books_used"] == 7 and data["books_reported"] == 6
    assert data["books_with_proxy"] == 6 and data["books_with_pub_year"] == 1
    assert data["missing_periods"] == [
        {"bucket_start": 1810, "bucket_end": 1819, "books": 1},
        {"bucket_start": 1820, "bucket_end": 1829, "books": 0},
    ]
    for record, expected in zip(data["timelines"], [(3, 0), (4, 8), (3, 0), (3, 0), (0, 0)]):
        rows = record["timeline"]
        assert [r["period"] for r in rows] == ["1802–1809", "1830–1838"]
        assert [r["books"] for r in rows] == [3, 3]
        assert [r["total_tokens"] for r in rows] == [25, 10]
        assert tuple(r["occurrences"] for r in rows) == expected
        for r, count in zip(rows, expected):
            assert r["freq_per_million"] == r["per_million"] == round(1e6 * count / r["total_tokens"], 2)


def test_explicit_basis_does_not_substitute_proxy_for_sparse_publication_years(catalogue):
    catalogue([("PG1", 1800, 1900, "en", "a\t1"), ("PG2", 1801, None, "en", "b\t1"),
               ("PG3", 1802, None, "en", "c\t1")])
    pub = word_freq_timelines(["a"], basis="pub_year", year_from=1900, year_to=1924)
    assert pub.ok and not pub.data["timelines"][0]["timeline"]
    assert pub.data["books_with_pub_year"] == 1 and not pub.data["books_with_proxy"]
    assert pub.data["missing_periods"] == [{"bucket_start": 1900, "bucket_end": 1924, "books": 1}]
    assert any(w.code == "sparse_periods" for w in pub.warnings)
    proxy = word_freq_timelines(["a"], basis="birth_plus_30")
    assert proxy.data["books_with_proxy"] == 3
    assert proxy.data["timelines"][0]["timeline"][0]["period"] == "1825–1849"


def test_table_preserves_word_order_clipped_dates_and_coverage(catalogue):
    catalogue([(f"PG{i}", 1774 + 20 * (i // 3), None, "en", "steam\t1\nfog\t3")
               for i in range(6)] + [("PG6", 1784, None, "en", "fog\t5")])
    result = word_freq_timelines(["Steam", "boat"], bucket_years=10, year_from=1803, year_to=1826)
    table, = extract_tables(result.tool, result.data)
    assert table["tool"] == "word_freq_timelines" and table["col_meta"] == {"word": {"kind": "word"}}
    records = [dict(zip(table["columns"], row)) for row in table["rows"]]
    assert [(r["word_order"], r["word"], r["period"]) for r in records] == [
        (i, word, period) for i, word in enumerate(["Steam", "boat"], start=1)
        for period in ["1803–1809", "1810–1819", "1820–1826"]]
    assert [r["occurrences"] for r in records] == [3, None, 3, 0, None, 0]
    assert [r["per_million"] for r in records] == [250000.0, None, 250000.0, 0.0, None, 0.0]
    assert records[1]["status"] == "insufficient_data" and records[1]["books"] == 1
    assert records[3]["status"] == "observed" and records[3]["total_tokens"] == 12
    assert all(r["scope_books_used"] == 7 and r["scope_books_reported"] == 6
               and r["scope_books_with_proxy"] == 7 and r["basis"] == "auto" for r in records)


def test_reference_across_batches_and_legacy_shape(catalogue):
    # More than one count-file batch, including one file larger than 1 MiB.
    records = [(f"PG{i}", 1770, None, "en", f"steam\t{i}\nrail\t7") for i in range(1, 131)]
    records += [("U1", 1770, None, "en", "long-unrelated-term\t2\n" * 60000 + "steam\t123")]
    catalogue(records)
    n = sum(range(1, 131)) + 123
    total = n + 130 * 7 + 120000
    pm = round(1e6 * n / total, 2)
    words = ["Steam", "rail"] + [f"target{i}" for i in range(48)]
    batch = word_freq_timelines(words)
    assert batch.ok and len(batch.data["timelines"]) == 50
    row, = batch.data["timelines"][0]["timeline"]
    assert (row["books"], row["total_tokens"], row["occurrences"], row["per_million"]) == (131, total, n, pm)
    assert batch.data["timelines"][1]["timeline"][0]["occurrences"] == 910
    assert rt.word_freq_timeline("Steam") == {
        "word": "steam", "basis": "auto", "bucket_years": 25,
        "axis_basis": "pub_year when known (OL enrichment), otherwise authoryearofbirth + 30",
        "timeline": [{"period": "1800-1824", "books": 131,
                      "total_tokens": total, "occurrences": n, "per_million": pm}],
    }


def test_sparse_legacy_counts_keep_book_boundaries(catalogue):
    catalogue([("PG1", 1800, None, "en", "bad\nsea\t2\nthree\t1\tfields\n"),
               ("PG2", 1800, None, "en", "bad"),
               ("PG3", 1800, None, "en", "sea\t0"),
               ("PG4", 1800, None, "en", "boat\t3\n\nsea\t1"),
               ("PG5", 1800, None, "en", "café\t1")])
    data = word_freq_timelines(["sea"]).data
    row, = data["timelines"][0]["timeline"]
    assert (row["books"], row["total_tokens"], row["occurrences"]) == (3, 7, 3)
    assert data["books_missing"] == 2


def test_invalid_counts_do_not_produce_zeroes(catalogue):
    catalogue([(f"PG{i}", 1800, None, "en", "sea\tnot-a-count") for i in range(3)])
    result = word_freq_timelines(["sea"])
    assert not result.ok and result.data is None


@pytest.mark.parametrize("legacy", [False, True])
def test_cancellation_stops_between_files_and_escapes_for_registry(catalogue, legacy):
    catalogue([(f"PG{i}", 1800, None, "en", "sea\t5") for i in range(3)])
    event = Event()
    budget = SimpleNamespace(cancel_event=event, remaining_s=lambda: 30)
    def read_one(path):
        event.set()
        return b"sea\t5"
    with patch.object(Path, "read_bytes", autospec=True, side_effect=read_one) as read, \
            pytest.raises(TimeoutError, match="cancel"), tool_deadline(budget, 30):
        if legacy:
            rt.word_freq_timeline("sea")
        else:
            word_freq_timelines(["sea", "boat"])
        pytest.fail("cancelled scan returned a partial result")
    assert read.call_count == 1


@pytest.mark.parametrize("kwargs", [
    {"words": []}, {"words": ["a"] * 51}, {"words": ["a", ""]}, {"words": "sea"},
    {"words": ["sea"], "bucket_years": 0}, {"words": ["sea"], "basis": "unknown"},
    {"words": ["sea"], "year_from": 1900, "year_to": 1880},
])
def test_bad_batch_never_reads_corpus(kwargs):
    with patch.object(rt, "_metadata_df") as metadata:
        result = word_freq_timelines(**kwargs)
    metadata.assert_not_called()
    assert not result.ok and result.error.type == "invalid_args"
