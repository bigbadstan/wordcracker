"""S6 webapp — table extraction from ToolResult for the SSE/xlsx path.

Turns a live ToolResult into zero or more plain tables
``{"tool", "columns", "rows", "col_meta"?}`` for:
  - SSE ``table`` events + the ``tables[]`` done-envelope (api_loop),
  - the xlsx export (one sheet per table),
  - clickable cells on the frontend (B105, via ``col_meta``).

N1 invariant (plan.md §2.4): **every cell is a native scalar**
(int | float | str | bool | None). numpy/pandas scalars are unwrapped via
``.item()``; nested structures are flattened to a compact JSON string as a
last resort. Numbers must stay numbers all the way into the xlsx cell —
``json.dumps(default=str)`` downstream is only a safety net for genuinely
unserialisable values, never the serialisation path for numerics.

``TABLE_EXTRACTORS`` is a registry ``{tool_name: extractor}`` for tools
whose payload needs bespoke shaping; everything else goes through the
generic shape-sniffing extractor (list[dict] → table; dict → its list[dict]
values, else one row of its scalars).
"""
from __future__ import annotations

import logging
import re
from typing import Any, Callable

from scripts.json_output import finite_numbers, public_json

log = logging.getLogger("wordcracker.table_extract")

# Columns that mark a cell as dispatchable back into chat (B105).
# Backend has shipped title+pg_id together since B100.
_RANKED_BOOK_TOOLS = {"top_books_by_country", "top_books_by_downloads", "top_books_by_recency"}
_BOOK_LABEL_COLS = ("title", "book", "book_title")
_WORD_COLS = ("word", "token", "ngram", "lemma")


def _scalar(v: Any) -> Any:
    """Table cell → native scalar. Numbers stay numbers (N1): a stringified
    number turns the xlsx cell into text and breaks sorting/sums."""
    if v is None or isinstance(v, (bool, int, float, str)):
        return finite_numbers(v)
    item = getattr(v, "item", None)        # numpy.int64 / float32 / bool_
    if callable(item):
        try:
            return _scalar(v.item())
        except (ValueError, TypeError):
            pass
    if isinstance(v, (list, tuple, dict)):
        # Nested values should be flattened by a bespoke extractor; this
        # is the generic fallback so the cell is at least readable.
        try:
            return public_json(v)
        except (TypeError, ValueError):
            return str(v)
    return str(v)


def _columns_of(records: list[dict]) -> list[str]:
    """Union of keys, ordered by first appearance. Private keys
    (``_render_note`` etc.) never reach the client."""
    cols: list[str] = []
    for rec in records:
        for k in rec:
            if isinstance(k, str) and k.startswith("_"):
                continue
            if k not in cols:
                cols.append(k)
    return cols


def _col_meta(columns: list[str], *, ranked_ids: bool = False) -> dict | None:
    """B105 — mark columns whose cells dispatch a chat query on click.
    Optional: absent meta simply means no clickable cells."""
    meta: dict = {}
    if "pg_id" in columns or ranked_ids:
        for c in columns:
            if c in _BOOK_LABEL_COLS:
                meta[c] = {"kind": "book", "id_col": "pg_id" if "pg_id" in columns else "id"}
                break
    for c in columns:
        if c in _WORD_COLS:
            meta[c] = {"kind": "word"}
            break
    return meta or None


def _is_record_list(v: Any) -> bool:
    return (isinstance(v, list) and len(v) > 0
            and all(isinstance(x, dict) for x in v))


def _table_from_records(tool: str, records: list[dict]) -> dict | None:
    columns = _columns_of(records)
    if not columns:
        return None
    table = {
        "tool": tool,
        "columns": columns,
        "rows": [[_scalar(rec.get(c)) for c in columns] for rec in records],
    }
    # Only these three book rankings call the edition column 'id'.
    # Other tools may expose unrelated identifiers under the same name.
    ranked_ids = tool in _RANKED_BOOK_TOOLS and all(
        isinstance(r.get("id"), str) and re.fullmatch(r"PG[0-9]+", r["id"]) for r in records)
    meta = _col_meta(columns, ranked_ids=ranked_ids)
    if meta:
        table["col_meta"] = meta
    return table


def _generic_extract(tool: str, data: Any) -> list[dict]:
    """Shape-sniffing fallback: covers the common v2 payload shapes."""
    if _is_record_list(data):
        t = _table_from_records(tool, data)
        return [t] if t else []
    if isinstance(data, dict):
        tables: list[dict] = []
        record_keys = [k for k, v in data.items()
                       if isinstance(k, str) and not k.startswith("_")
                       and k != "metric_explanations" and _is_record_list(v)]
        for key in record_keys:
            name = tool if len(record_keys) == 1 else f"{tool}.{key}"
            t = _table_from_records(name, data[key])
            if t:
                tables.append(t)
        if tables:
            return tables
        # Flat scalar dict (e.g. per-author stats) → single-row table.
        scalars = {k: v for k, v in data.items()
                   if isinstance(k, str) and not k.startswith("_")
                   and (v is None or isinstance(v, (bool, int, float, str))
                        or callable(getattr(v, "item", None)))}
        if len(scalars) >= 2:
            t = _table_from_records(tool, [scalars])
            return [t] if t else []
    return []


def _timeline_extract(tool: str, data: Any) -> list[dict]:
    """Long form for SSE and worksheets. A gap is never a measured zero."""
    if not isinstance(data, dict) or not _is_record_list(data.get("timelines")):
        return []
    records = []
    coverage = {"scope_" + key: data.get(key) for key in (
        "books_matched", "books_used", "books_missing", "books_reported",
        "books_with_pub_year", "books_with_proxy",
    )}
    gaps = data.get("missing_periods") or []
    for order, series in enumerate(data["timelines"], start=1):
        periods = [(r, "observed") for r in series.get("timeline", [])]
        periods.extend((r, "insufficient_data") for r in gaps)
        for row, status in sorted(periods, key=lambda pair: pair[0]["bucket_start"]):
            start, end = row["bucket_start"], row["bucket_end"]
            records.append({
                "word": series["word"], "word_order": order, "period": f"{start}–{end}",
                "bucket_start": start, "bucket_end": end, "status": status,
                "books": row["books"], "total_tokens": row.get("total_tokens"),
                "occurrences": row.get("occurrences"), "per_million": row.get("per_million"),
                "basis": data.get("basis"), "min_books_per_bucket": data.get("min_books_per_bucket"),
                **coverage,
            })
    table = _table_from_records(tool, records)
    return [table] if table else []


def _affinity_extract(tool: str, data: Any) -> list[dict]:
    # Legacy "words" is an alias for "top", not a second lexical series.
    if isinstance(data, dict) and data.get("top") and data.get("top") == data.get("words"):
        data = {k: v for k, v in data.items() if k != "words"}
    return _generic_extract(tool, data)


def _research_extract(tool: str, data: Any) -> list[dict]:
    if not isinstance(data, dict) or "left" not in data or "right" not in data:
        return _generic_extract(tool, data)
    # Preserve sample sizes and names in data-only mode and in Excel too.
    source = {}
    for key, suffix in (("left", "a"), ("right", "b")):
        side = data[key]
        source["source_" + suffix] = side.get("author", "SPGC")
        for field in ("books", "matched", "tokens"):
            source[field + "_" + suffix] = side.get(field)
    return _generic_extract(tool, [{"word": r["word"], **r, **source,
                                    "limited_coverage": data["partial"]} for r in data["rows"]])


def _book_opening_extract(tool: str, data: Any) -> list[dict]:
    # The opening passage is evidence for the summary, not a notebook cell.
    return _generic_extract(tool, data.get("examples")) if isinstance(data, dict) else []


TABLE_EXTRACTORS: dict[str, Callable[[str, Any], list[dict]]] = {
    "affinity_by_author": _affinity_extract,
    "affinity_by_book": _affinity_extract,
    "research_word_set": _research_extract,
    "book_opening": _book_opening_extract,
    "word_freq_timelines": _timeline_extract,
}


def extract_tables(tool: str, data: Any) -> list[dict]:
    """Public entry: ToolResult.tool + ToolResult.data → list of tables.
    Never raises — a table we failed to extract is a missing nicety, not a
    broken stream."""
    try:
        extractor = TABLE_EXTRACTORS.get(tool, _generic_extract)
        return extractor(tool, data)
    except Exception:
        log.exception("table extraction failed for tool=%s", tool)
        return []
