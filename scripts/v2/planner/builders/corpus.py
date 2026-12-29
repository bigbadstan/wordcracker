"""Corpus / meta-level plan builders.

`introduction`, `corpus_meta`, `corpus_extremum`, `out_of_scope`.

Phase 4 / T4 (REMEDIATION_BRIEF) — extracted from plan.py.
"""
from __future__ import annotations

import re

from scripts.v2.planner.entities import Entities
from scripts.v2.planner.builders._common import PlanStep, QueryPlan


def _plan_introduction(e: Entities) -> QueryPlan:
    return QueryPlan(
        intent="introduction", entities=e, steps=[],
        expected_cost="cheap",
        explain="ответил без вызова tools — это representational/self-intro",
    )


_BOOK_COUNT = re.compile(
    r"(?:сколько (?:у тебя |всего )?(?:книг|книжек)(?: всего| сейчас)?"
    r"(?: в (?:корпусе|базе(?: данных)?|коллекции|библиотеке)| у тебя)?(?: сейчас| всего)?"
    r"|how many books(?: are there| do you have| are available)?"
    r"(?: in (?:the |your )?(?:corpus|collection|database|library))?(?: in total)?)"
)


def _plan_corpus_meta(e: Entities) -> QueryPlan:
    # Only plain totals can skip the detailed overview. Questions about
    # coverage, authors, years or index progress still need its other data.
    raw = (e.raw_misc or {}).get("raw_text") or ""
    text = " ".join(raw.casefold().split()).rstrip(" ?!.")
    args = {"count_only": True} if _BOOK_COUNT.fullmatch(text) else {}
    return QueryPlan(
        intent="corpus_meta", entities=e,
        steps=[PlanStep(tool="corpus_overview", args=args)],
        expected_cost="cheap",
        explain="вызову corpus_overview",
    )


def _plan_corpus_extremum(e: Entities) -> QueryPlan:
    """«Самый плодовитый/популярный автор» — singleton case of top_authors_by.

    For extracted popularity requests, distinguish an explicit metric
    from the extractor's generic downloads hint. Keep the raw-text
    fallback for callers that construct Entities without metric hints.
    """
    raw = (e.raw_misc or {}).get("raw_text", "") or ""
    raw_lc = raw.lower()
    if any(w in raw_lc for w in ("скачив", "скачк", "загруз", "download", "читаем")):
        metric = "downloads"
    elif any(w in raw_lc for w in ("плодовит", "написал", "prolific", "books", "книг", "произведен")):
        metric = "books"
    elif e.top_metric == "downloads" and ("популярн" in raw_lc or "popular" in raw_lc):
        return QueryPlan(
            intent="clarify", entities=e, steps=[], needs_clarify=True,
            authoritative_clarify=True,
            clarify_question="Как измерять популярность автора — по числу скачиваний или по количеству книг?",
            explain="author popularity requires a ranking metric",
        )
    elif any(w in raw_lc for w in ("популярн", "popular", "read")):
        metric = "downloads"
    else:
        metric = "books"   # safe default
    return QueryPlan(
        intent="corpus_extremum", entities=e,
        steps=[PlanStep(tool="top_authors_by",
                        args={"metric": metric, "top": 1})],
        expected_cost="medium",
        explain=f"corpus_extremum → top_authors_by(metric={metric}, top=1)",
    )


def _plan_out_of_scope(e: Entities) -> QueryPlan:
    return QueryPlan(
        intent="out_of_scope", entities=e, steps=[],
        out_of_scope_reason=(
            "Я аналитик корпуса Project Gutenberg, не генератор. "
            "Не пишу художку и не отвечаю на запросы вне корпуса. "
            "Могу показать фирменные слова, биграммы, обороты автора."
        ),
        explain="out_of_scope refusal",
    )
