"""Book rankings and emotion profiles."""
from __future__ import annotations

import re
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[3]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from scripts.json_output import finite_numbers
from scripts.v2.tool_registry import tool
from scripts.v2._types import Coverage, ToolResult, ToolWarning
from scripts.v2.contracts import v1_contract
from scripts.v2.contracts.schemas import (
    V1TopBooksByDownloads, V1TopBooksByRecency, V1BookEmotionProfile,
)


_TEXTS = Path("/workspace/raw_text")
_INDEX = re.compile(r"^(?:an? |the )?(?:index (?:of|to)|catalogue of) (?:the )?project gutenberg\b", re.I)
_EDITION = re.compile(r"(?i)(?:\s*[:;,—-]?\s*[\[(]?illustrated[\])]?)$")


_EXCLUDE_IDS = {"type": "array", "maxItems": 100, "items": {"type": "string", "pattern": "^PG[1-9][0-9]{0,8}$"}}


def _valid_exclusions(values, for_reading):
    return values is None or (
        for_reading is True and isinstance(values, list) and len(values) <= 100
        and all(isinstance(pg, str) and re.fullmatch(r"PG[1-9][0-9]{0,8}", pg) for pg in values)
    )


def _reading_candidates(rows, top, exclude_pg_ids=None):
    """Within a bounded slice of the ranking, prefer distinct available texts.

    A catalogue entry can be a missing file, a duplicate or a Gutenberg
    index. None should consume a readability call or break a notebook edit.
    Do not interpolate arbitrary metadata in a file name.
    """
    chosen, seen, ids = [], set(), set(exclude_pg_ids or ())
    for row in rows:
        pg, title = row.get("id"), row.get("title")
        if (not isinstance(pg, str) or not re.fullmatch(r"PG[1-9][0-9]*", pg) or pg in ids
                or not isinstance(title, str) or not title.strip() or _INDEX.search(title.strip())):
            continue
        key = (row.get("author"), _EDITION.sub("", title.strip()).casefold().removeprefix("the "))
        if key in seen or not (_TEXTS / (pg.lower() + ".txt")).is_file():
            continue
        seen.add(key)
        ids.add(pg)
        chosen.append(row)
        if len(chosen) >= top:
            break
    return chosen


@tool(
    name="top_books_by_country",
    category="books",
    description="Книги по скачиваниям с фильтром страны автора (ISO-2) и языка текста.",
    input_schema={
        "type": "object",
        "properties": {
            "country": {"type": "string", "description": "ISO-2, e.g. GB or US"},
            "top": {"type": "integer", "minimum": 1, "maximum": 100},
            "lang": {"type": "string", "description": "default en"},
            "author_regex": {"type": "string"},
            "for_reading": {"type": "boolean"},
            "exclude_pg_ids": _EXCLUDE_IDS,
        },
        "required": ["country"],
    },
    requires=[], cost="cheap", cacheable=False,
)
def top_books_by_country(country: str, top: int = 20, lang: str = "en",
                         author_regex: str | None = None, for_reading: bool = False,
                         exclude_pg_ids: list[str] | None = None) -> ToolResult:
    """Filter *before* taking the pool. Never fall back to the global list.

    Use the existing corpus selector, whose geo index is refreshed by mtime.
    The row format matches top_books_by_downloads for pg_id@rank injection.
    """
    import pandas as pd
    from scripts.rag_tools import _authors_geo_df, _select_books

    name = "top_books_by_country"
    cc = country.strip().upper() if isinstance(country, str) else ""
    query = {"country": cc, "lang": lang, "top": top, "author_regex": author_regex}
    if not _valid_exclusions(exclude_pg_ids, for_reading):
        return ToolResult.fail(name, "invalid_args", "Invalid reading exclusions.", query=query)
    if (len(cc) != 2 or not cc.isascii() or not cc.isalpha()
            or type(top) is not int or not 1 <= top <= 100):
        return ToolResult.fail(name, "invalid_args",
                               "Нужны код страны ISO-2 и число книг от 1 до 100.",
                               query=query)
    geo = _authors_geo_df()
    if geo is None or not geo["country_code"].eq(cc).any():
        return ToolResult.fail(name, "not_found",
                               f"Нет данных о привязке авторов к стране {cc}.",
                               query=query)
    books = _select_books(author_regex or ".*", lang=lang, country=cc).copy()
    books["downloads"] = pd.to_numeric(books["downloads"], errors="coerce")
    # Missing downloads are unknown, not zero. Repeated geo/catalogue
    # rows for one edition must not occupy multiple places in the pool.
    books = books[books["id"].fillna("").str.fullmatch(r"PG[0-9]+")
                  & books["downloads"].between(0, 2**63 - 1)]
    books = books.sort_values(["downloads", "id"], ascending=[False, True]).drop_duplicates("id")
    if exclude_pg_ids:
        books = books[~books["id"].isin(exclude_pg_ids)]
    ranked = books.head(top * 5 if for_reading else top)
    rows = [
        {"id": row.id, "title": row.title if pd.notna(row.title) else None,
         "author": row.author if pd.notna(row.author) else None,
         "downloads": int(row.downloads)}
        for row in ranked.itertuples(index=False)
    ]
    if for_reading:
        query.update(for_reading=True)
        rows = _reading_candidates(rows, top)
    result = ToolResult.success(
        tool=name, query=query,
        data={"top_n": top, "lang": lang, "country": cc,
              "author_regex": author_regex, "top": rows},
        coverage=Coverage(books_matched=len(rows), books_total=len(books)),
    )
    _attach_top_books_view(result, rows, metric="downloads", top=top,
                           author_regex=author_regex)
    return result


@tool(
    name="top_books_by_downloads",
    category="books",
    description=(
        "Топ-N самых скачиваемых книг. Опциональный author_regex для one-author top."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "top":          {"type": "integer", "description": "default 20"},
            "lang":         {"type": "string",  "description": "default 'en'"},
            "author_regex": {"type": "string"},
            "for_reading": {"type": "boolean"},
            "exclude_pg_ids": _EXCLUDE_IDS,
        },
        "required": [],
    },
    requires=[],
    cost="cheap",
    cacheable=True,
    wrapper_version="v3-finite-metadata",
)
@v1_contract(v1_fn="scripts.rag_tools.top_books_by_downloads",
             schema=V1TopBooksByDownloads)
def top_books_by_downloads(top: int = 20, lang: str = "en",
                           author_regex: str | None = None, for_reading: bool = False,
                           exclude_pg_ids: list[str] | None = None) -> ToolResult:
    from scripts.rag_tools import top_books_by_downloads as _v1
    if for_reading and (type(top) is not int or not 1 <= top <= 100):
        return ToolResult.fail("top_books_by_downloads", "invalid_args", "Expected 1–100 books.")
    if not _valid_exclusions(exclude_pg_ids, for_reading):
        return ToolResult.fail("top_books_by_downloads", "invalid_args", "Invalid reading exclusions.")
    # Preserve the normal oversampling allowance even if every read edition
    # was at the very top of the ranking. Exclude IDs before deduplicating.
    limit = top * 5 + len(exclude_pg_ids or ()) if for_reading else top
    raw = finite_numbers(_v1(top=limit, lang=lang, author_regex=author_regex))
    query = {"top": top, "lang": lang, "author_regex": author_regex}
    if isinstance(raw, dict) and raw.get("error"):
        return ToolResult.fail(tool="top_books_by_downloads",
                               err_type="not_found",
                               message=str(raw["error"]), query=query)
    rows = (raw.get("top") if isinstance(raw, dict) else None) or []
    if for_reading:
        query.update(for_reading=True)
        rows = _reading_candidates(rows, top, exclude_pg_ids)
        raw = dict(raw, top_n=top, top=rows)
    result = ToolResult.success(
        tool="top_books_by_downloads", data=raw,
        coverage=Coverage(books_matched=len(rows), books_total=-1),
        query=query,
    )
    _attach_top_books_view(result, rows, metric="downloads", top=top,
                            author_regex=author_regex)
    return result


@tool(
    name="top_books_by_recency",
    category="books",
    description=(
        "Топ-N свежих книг. metric='pg_id' (date added to PG, default) | "
        "'pub_year' (real publication year via Open Library enrichment)."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "top":          {"type": "integer", "description": "default 20"},
            "lang":         {"type": "string",  "description": "default 'en'"},
            "author_regex": {"type": "string"},
            "metric":       {"type": "string",
                             "enum": ["pg_id", "pub_year"],
                             "description": "default 'pg_id'"},
        },
        "required": [],
    },
    requires=[],
    cost="cheap",
    cacheable=True,
    wrapper_version="v3-finite-metadata",
)
@v1_contract(v1_fn="scripts.rag_tools.top_books_by_recency",
             schema=V1TopBooksByRecency)
def top_books_by_recency(top: int = 20, lang: str = "en",
                         author_regex: str | None = None,
                         metric: str = "pg_id") -> ToolResult:
    from scripts.rag_tools import top_books_by_recency as _v1
    raw = finite_numbers(_v1(top=top, lang=lang, author_regex=author_regex, metric=metric))
    query = {"top": top, "lang": lang, "author_regex": author_regex,
             "metric": metric}
    if isinstance(raw, dict) and raw.get("error"):
        err = str(raw["error"])
        # pub_year metric can fall back when batch isn't done — that's a
        # warning, not a hard error: surface to caller as not_found so the
        # planner can suggest the fallback metric.
        return ToolResult.fail(tool="top_books_by_recency", err_type="not_found",
                               message=err, query=query)
    rows = (raw.get("top") if isinstance(raw, dict) else None) or []
    result = ToolResult.success(
        tool="top_books_by_recency", data=raw,
        coverage=Coverage(books_matched=len(rows), books_total=-1),
        query=query,
    )
    _attach_top_books_view(result, rows, metric=metric, top=top,
                            author_regex=author_regex)
    return result


@tool(
    name="book_emotion_profile",
    category="books",
    description=(
        "Эмоциональный профиль книги через NRC: counts per emotion "
        "(fear/joy/anger/sadness/anticipation/disgust/surprise/trust)."
    ),
    input_schema={
        "type": "object",
        "properties": {"pg_id": {"type": "string"}},
        "required": ["pg_id"],
    },
    requires=["book"],
    cost="cheap",
    cacheable=True,
    # W-3 (2026-05-24) — wrapper now also stamps `raw["emotions"]` as
    # a flat list-of-rows so the LLM render payload no longer has to
    # join `share_among_primary_emotions` × `per_million` mentally
    # (that join failing was the «Вхождений» = «—» symptom). Bumping
    # the version invalidates cached results from v4 which lacked the
    # `emotions` key.
    wrapper_version="v5-w3-emotion-rows",
)
@v1_contract(v1_fn="scripts.rag_tools.book_emotion_profile",
             schema=V1BookEmotionProfile)
def book_emotion_profile(pg_id: str) -> ToolResult:
    if not pg_id or (isinstance(pg_id, str) and not pg_id.strip()):
        return ToolResult.fail(
            tool="book_emotion_profile", err_type="invalid_args",
            message="pg_id is required and must be non-empty (e.g. 'PG84')",
            query={"pg_id": pg_id},
        )
    from scripts.rag_tools import book_emotion_profile as _v1
    raw = _v1(pg_id=pg_id)
    query = {"pg_id": pg_id}
    if isinstance(raw, dict) and raw.get("error"):
        return ToolResult.fail(tool="book_emotion_profile", err_type="not_found",
                               message=str(raw["error"]), query=query)
    result = ToolResult.success(
        tool="book_emotion_profile", data=raw,
        coverage=Coverage(books_matched=1, books_total=1),
        query=query,
    )
    _attach_emotion_profile_view(result, raw, pg_id)
    return result


# =====================================================================
# v5 Phase 2.5 — view emission helpers
# =====================================================================


def _attach_top_books_view(result, rows, *, metric: str, top: int,
                             author_regex: str | None = None) -> None:
    try:
        from scripts.v2 import view_builders as vb
        from scripts.v2.view_types import DataValidity, EmptyReason
        headline_parts = [f"Топ книг по {metric}"]
        if author_regex:
            headline_parts.append(
                f"автор {author_regex.lstrip('^').rstrip(',').strip()}"
            )
        headline = " — ".join(headline_parts)

        if not rows:
            view = vb.build_top_n_table(
                rows=[], columns=["rank", "title", "author", metric],
                headline=headline,
                empty_reason=EmptyReason.NO_RECORDS_IN_CORPUS,
                empty_message_ru="В корпусе нет книг по запросу.",
                empty_message_en="No matching books.",
                language="ru",
            )
            vb.attach_view(result, view,
                           data_validity=DataValidity.EMPTY_UNEXPECTED)
            return

        view_rows = []
        for i, r in enumerate(rows[:top], start=1):
            if not isinstance(r, dict):
                continue
            # V1TopBooksByDownloads / V1TopBooksByRecency row_keys:
            # The edition ID lives under 'id'. A download count cannot
            # substitute for an absent PG identifier.
            v = r.get("id") if metric == "pg_id" else r.get(metric)
            view_rows.append({
                "rank": i,
                "title": r.get("title") or "—",
                "author": r.get("author") or "—",
                metric: v if v is not None else "—",
            })
        view = vb.build_top_n_table(
            rows=view_rows,
            columns=["rank", "title", "author", metric],
            headline=headline,
            requested_n=top,
            language="ru",
        )
        vb.attach_view(result, view, data_validity=DataValidity.OK)
    except (ValueError, TypeError, KeyError, AttributeError, IndexError):
        import logging
        logging.getLogger("wordcracker.v2.tools.books.top_books").exception(
            "top_books view emission failed"
        )


def _build_emotion_rows(raw: dict) -> list[dict]:
    """Project v1's dict-of-dicts (`share_among_primary_emotions`,
    `per_million`) into a flat list of typed rows the renderer template
    and the LLM render payload can both read.

    W-3 (2026-05-24): the LLM-render path used to receive only the raw
    dict-of-dicts shape; the LLM had to mentally JOIN share + per_million
    per emotion to fill the «Вхождений» column. When the join failed —
    Stan persona Q4/Q12 «Эмоциональный профиль Frankenstein» — that
    column rendered with «—» in every cell. Exposing a normalized list
    of `{emotion, share, count, per_million}` rows removes the join
    burden: the LLM iterates rows, renders one cell per documented key.
    """
    share_raw = raw.get("share_among_primary_emotions")
    per_million_raw = raw.get("per_million")
    emotions_raw = share_raw or per_million_raw or {}
    emotions: list[dict] = []
    if not isinstance(emotions_raw, dict):
        return emotions
    values = [v for v in emotions_raw.values()
              if isinstance(v, (int, float))]
    total = sum(values) if values else 0
    already_shares = (0.95 <= total <= 1.05) and bool(share_raw)
    per_million_for: dict = (per_million_raw
                              if isinstance(per_million_raw, dict)
                              else {})
    for emo, val in emotions_raw.items():
        if not isinstance(val, (int, float)):
            continue
        pm_val = per_million_for.get(emo)
        if already_shares:
            share = float(val)
            # Show per-million frequency as count (more meaningful
            # than the share fraction) — E24 «Вхождений» column.
            count = (round(float(pm_val))
                      if isinstance(pm_val, (int, float)) else None)
        else:
            share = (float(val) / total) if total else 0.0
            count = (round(float(val))
                      if isinstance(val, (int, float)) else None)
        emotions.append({
            "emotion": emo,
            "share": share,
            "count": count,
            # Renderer-friendly alias so a column-name guess of
            # «per_million» still hits a value. Identical to count when
            # v1 surfaces per_million directly.
            "per_million": (float(pm_val)
                             if isinstance(pm_val, (int, float))
                             else (float(val) if not already_shares
                                                  and isinstance(val, (int, float))
                                                  else None)),
        })
    # Sort emotions by share descending so the table leads with the
    # dominant emotions; matches what the typed-view template would do.
    emotions.sort(key=lambda x: x.get("share") or 0, reverse=True)
    return emotions


def _attach_emotion_profile_view(result, raw, pg_id: str) -> None:
    # E15 P0 FIX (2026-05-22): v1 book_emotion_profile (rag_tools.py:1900)
    # returns keys `per_million` (dict {emo: float}),
    # `share_among_primary_emotions` (dict {emo: share}), and
    # `sample_anchor_words`, NOT `emotions`/`profile`/`distribution`.
    # View has been silently empty since Phase 2.5. Same class as B-R14-7
    # / E9 / E14b / E15. Read v1's actual keys first; legacy names kept
    # as fallback for test mocks.
    try:
        from scripts.v2 import view_builders as vb
        from scripts.v2.view_types import DataValidity
        if not isinstance(raw, dict):
            return
        # V1BookEmotionProfile canonical: title, share_among_primary_emotions,
        # per_million, sample_anchor_words.
        title = raw.get("title") or pg_id
        emotions = _build_emotion_rows(raw)
        # W-3 (2026-05-24) — surface the normalized row list on raw so
        # the LLM render payload sees the same rows the typed-view
        # template would render. `_normalize_payload_tool_results`
        # iterates lists-of-dicts; without `emotions` the LLM only saw
        # dict-of-dicts (share + per_million) and dropped the join.
        raw["emotions"] = emotions
        # V1BookEmotionProfile doesn't expose `dominant`/`top_emotions` at
        # top level; compute from emotions list.
        dominant: list = [e["emotion"] for e in emotions[:3]]
        view = vb.build_emotion_profile(
            book_title=title,
            pg_id=pg_id,
            emotions=emotions,
            dominant=dominant,
            language="ru",
        )
        vb.attach_view(result, view, data_validity=DataValidity.OK)
    except (ValueError, TypeError, KeyError, AttributeError, IndexError):
        import logging
        logging.getLogger("wordcracker.v2.tools.books.top_books").exception(
            "book_emotion_profile view emission failed"
        )
