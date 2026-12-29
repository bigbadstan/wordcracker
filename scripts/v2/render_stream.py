"""Read the Ollama-compatible NDJSON stream, including reasoning bridges."""
from __future__ import annotations

import logging

from scripts.v2.llm_response import (
    MalformedReasoning, completed, strict_loads, visible_parts,
)

log = logging.getLogger(__name__)


class RenderStreamError(RuntimeError):
    """The provider failed to deliver a complete, user-visible answer."""


class RenderCancelled(Exception):
    """The client disconnected while the provider was generating."""


def read_render(response, cancel_event, on_delta=None):
    """Require a terminal frame. Never promote a partial table to success."""
    terminal = {}

    def pieces():
        for raw in response.iter_lines():
            if cancel_event.is_set():
                raise RenderCancelled("client disconnected during render")
            if not raw or not raw.strip():
                continue
            if terminal:
                raise RenderStreamError("data after completion")
            try:
                frame = strict_loads(raw)
            except (ValueError, TypeError, RecursionError) as exc:
                raise RenderStreamError("invalid stream frame") from exc
            if not isinstance(frame, dict) or frame.get("error"):
                raise RenderStreamError("provider error")
            if frame.get("truncated") or any(
                frame.get(key) not in (None, "", "stop", "eos", "end_turn")
                for key in ("done_reason", "finish_reason")
            ):
                raise RenderStreamError("generation stopped early")
            if not isinstance(frame.get("done", False), bool):
                raise RenderStreamError("invalid completion flag")
            if frame.get("done") and not completed(frame):
                raise RenderStreamError("invalid terminal frame")
            message = frame.get("message", {})
            if not isinstance(message, dict):
                raise RenderStreamError("invalid message")
            part = message.get("content")
            if part is not None and not isinstance(part, str):
                raise RenderStreamError("invalid content")
            if part:
                yield part
            if frame.get("done"):
                terminal.update(frame)
        if cancel_event.is_set():
            raise RenderCancelled("client disconnected during render")
        if not terminal:
            raise RenderStreamError("missing completion frame")

    parts = []
    try:
        response.raise_for_status()
        for delta in visible_parts(pieces()):
            parts.append(delta)
            if on_delta is not None:
                try:
                    on_delta(delta)
                except Exception:
                    log.exception("render on_delta consumer failed")
                    on_delta = None
    except MalformedReasoning as exc:
        raise RenderStreamError(str(exc)) from exc
    finally:
        response.close()
    answer = "".join(parts).strip()
    if not answer:
        raise RenderStreamError("empty final answer")
    return answer, terminal
