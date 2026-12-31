"""S6 webapp — streaming agent loop for the wordcracker-api HTTP layer.

``stream_answer()`` adapts the v2 pipeline's ``ask_stream()`` events to the
public SSE contract (plan.md §4 / docs/webapp.md):

    token | tool_call | tool_result | table | trace | error | done

Yields ``{"event": str, "data": dict}``. Invariants:
  - the stream ALWAYS ends with a single ``done`` event (even after
    ``error``) whose envelope carries ``stop_reason``;
  - table cells are native scalars (N1 — see scripts/v2/table_extract.py);
  - ``data_only=True`` skips the renderer (and critic/audit) — tables +
    empty ``answer_md``; clarify/out-of-scope text still comes through;
  - client disconnect (``.close()`` on this generator) sets the
    cancel_event so the in-flight Ollama generation aborts within ~1 token.

chat_server (:8890) keeps its own frame format and shares only the
public metadata and terminal status helpers.
"""
from __future__ import annotations

import logging
import threading
import uuid
from typing import Iterator

from scripts.v2 import rag_v2
from scripts.v2.table_extract import extract_tables

log = logging.getLogger("wordcracker.api_loop")

_TOOL_MESSAGES = frozenset({
    "Время ожидания истекло.", "Данные не найдены.", "Нужно уточнить параметры запроса.",
    "Сервис перегружен.", "Не удалось получить данные.",
})


def public_event(event: dict) -> dict:
    """Only public trace fields belong in either browser's SSE stream."""
    hidden = {"error", "exception", "traceback", "thinking", "reasoning", "debug",
              "reasoning_content", "rationale", "explain", "render_hint"}
    result = {k: v for k, v in event.items() if k not in hidden and not k.startswith("_")}
    if event.get("event") == "tool_result" and event.get("ok") is not True:
        if result.get("summary") not in _TOOL_MESSAGES:
            result["summary"] = "Не удалось получить данные."
    if isinstance(event.get("tool_calls"), list):
        result["tool_calls"] = []
        for call in event["tool_calls"]:
            item = {k: v for k, v in call.items()
                    if k in ("name", "args", "runtime_ms", "ok", "optional", "result_summary")}
            if item.get("ok") is False and item.get("result_summary") not in _TOOL_MESSAGES:
                item["result_summary"] = "Не удалось получить данные."
            result["tool_calls"].append(item)
    if event.get("event") == "critic" and event.get("status") != "checked":
        result.pop("summary", None)
    return result


def final_status(event, *, budget=False, failed=False, optional_miss=False):
    """An explicit terminal failure can never upgrade to a completed answer."""
    reason = event.get("stop_reason", "complete")
    if budget or reason == "max_iterations":
        reason = "max_iterations"
    elif failed or reason != "complete":
        reason = "tool_error"
    return {"stop_reason": reason,
            "partial": reason != "complete" or optional_miss or event.get("partial") is True}


def _ev(event: str, data: dict) -> dict:
    return {"event": event, "data": data}


def stream_answer(question: str, data_only: bool = False,
                  **ask_kwargs) -> Iterator[dict]:
    """Run one query through the v2 pipeline, yielding contract events.

    ``ask_kwargs`` pass through to ``ask_stream`` (model, ollama_host —
    used by tests to point at a stub)."""
    query_id = str(uuid.uuid4())
    cancel_event = ask_kwargs.pop("cancel_event", None) or threading.Event()

    tables: list[dict] = []
    tool_trace: list[dict] = []
    answer_md = ""
    streamed_tokens = False
    saw_error = False
    tool_failed = False
    optional_miss = False
    budget_exceeded = False
    saw_answer = False
    joined = False
    personal = (ask_kwargs.get("research") or {}).get("action") == "reader"

    def _envelope(event: dict) -> dict:
        return {
            "query_id": query_id,
            **({"research": event["research"]} if "research" in event else {}),
            "answer_md": answer_md,
            "tables": tables,
            "entities": [],          # always [] until Sprint 10
            "tool_trace": tool_trace,
            "data_only": data_only,
            **final_status(event, budget=budget_exceeded,
                           failed=saw_error or tool_failed or any(t["ok"] is None for t in tool_trace),
                           optional_miss=optional_miss),
        }

    inner = rag_v2.ask_stream(
        question,
        cancel_event=cancel_event,
        stream_render=True,
        skip_render=data_only,
        **ask_kwargs,
    )
    try:
        for ev in inner:
            kind = ev.get("event")
            if kind == "plan" and ev.get("_join_readability"):
                joined = True
            if kind in ("start", "thinking", "reasoning", "reasoning_content"):
                continue
            if kind == "render_token":
                streamed_tokens = True
                # A draft can be replaced during review. Only 'answer'
                # may populate the authoritative done envelope.
                yield _ev("token", {"delta": ev.get("delta") or ""})
            elif kind == "tool_call":
                args = ev.get("args") or {}
                tool_trace.append({"name": ev.get("name"), "args": args,
                                   "elapsed": None, "ok": None})
                yield _ev("tool_call", {"name": ev.get("name"), "args": args,
                                        **{k: ev[k] for k in ("step_idx", "total") if k in ev}})
            elif kind == "tool_result":
                name = ev.get("name")
                ok = ev.get("ok") is True
                elapsed = round((ev.get("ms") or 0) / 1000.0, 3)
                tool_failed |= not ok and ev.get("optional") is not True
                optional_miss |= not ok and ev.get("optional") is True
                for entry in reversed(tool_trace):
                    if entry["name"] == name and entry["elapsed"] is None:
                        entry["elapsed"] = elapsed
                        entry["ok"] = ok
                        break
                yield _ev("tool_result",
                          {"name": name, "elapsed": elapsed, "ok": ok,
                           **{k: ev[k] for k in ("step_idx", "total") if k in ev},
                           "optional": ev.get("optional") is True})
                tr = ev.get("_result")   # live ToolResult (stream_render=True)
                # Personal recommendations and paired reading produce a joined table.
                # Streaming the download pool first would contradict that order.
                if tr is not None and ok and not personal and not joined:
                    for table in extract_tables(tr.tool, tr.data):
                        tables.append(table)
                        yield _ev("table", table)
            elif kind == "answer":
                text = ev.get("text")
                saw_answer = isinstance(text, str) and (data_only or bool(text.strip()))
                if not saw_answer:
                    answer_md = ""
                    continue
                answer_md = text  # authoritative (critic/audit annotations)
                if text and not streamed_tokens:
                    # Non-streamed short-circuits: repeat / clarify /
                    # out_of_scope / introduction — one full-text token.
                    yield _ev("token", {"delta": text})
            elif kind == "error":
                saw_error = True
                yield _ev("error", {"message": "Не удалось завершить запрос.",
                                    "kind": "renderer" if ev.get("kind") == "renderer"
                                    else "pipeline"})
            elif kind == "done":
                if not saw_answer and not saw_error:
                    saw_error = True
                    yield _ev("error", {"message": "Ответ прерван.", "kind": "pipeline"})
                if personal or joined:
                    saved = (ev.get("research") or {}).get("result") or {}
                    for table in saved.get("tables", []):
                        if table.get("tool") in {"reader_books", "author_readability",
                                                 "affinity_by_author", "affinity_by_book"}:
                            tables.append(table)
                            yield _ev("table", table)
                yield _ev("done", _envelope(ev))
                return
            elif kind == "budget_exceeded":
                budget_exceeded = True
                yield _ev("trace", {"kind": kind})
            elif kind:
                # Known trace events + forward-compat: anything new from
                # the v2 pipeline flows into the trace block; the client
                # ignores unknown kinds.
                yield _ev("trace", {**{k: v for k, v in public_event(ev).items()
                                       if k != "event"}, "kind": kind})
        # The pipeline returned without a terminal event.
        answer_md = ""
        if not saw_error:
            yield _ev("error", {"message": "Ответ прерван.", "kind": "pipeline"})
        yield _ev("done", _envelope({"stop_reason": "tool_error"}))
    except GeneratorExit:
        # Client disconnected — abort the in-flight Ollama generation
        # (lands within ~1 token, see plan.md §3.4) and let the inner
        # generator unwind.
        cancel_event.set()
        raise
    except Exception:
        log.exception("stream_answer: pipeline failed")
        answer_md = ""
        saw_error = True
        yield _ev("error", {"message": "Не удалось завершить запрос.",
                            "kind": "pipeline"})
        yield _ev("done", _envelope({"stop_reason": "tool_error"}))
    finally:
        inner.close()
