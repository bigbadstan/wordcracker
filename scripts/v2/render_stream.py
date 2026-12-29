"""Read the Ollama-compatible NDJSON stream, including reasoning bridges."""
from __future__ import annotations

import json
import logging

log = logging.getLogger(__name__)


class RenderStreamError(RuntimeError):
    """The provider failed to deliver a complete, user-visible answer."""


class RenderCancelled(Exception):
    """The client disconnected while the provider was generating."""


def _visible_parts(pieces):
    """Hide even split inline thinking tags without buffering the answer."""
    pending = ""
    thinking = False
    for piece in pieces:
        pending += piece
        while pending:
            head, lt, tail = pending.partition("<")
            if head and not thinking:
                yield head
            pending = lt + tail
            if not lt:
                break
            if pending.startswith("<think>"):
                if thinking:
                    raise RenderStreamError("nested reasoning")
                thinking = True
                pending = pending[7:]
            elif pending.startswith("</think>"):
                if not thinking:
                    raise RenderStreamError("unmatched reasoning terminator")
                thinking = False
                pending = pending[8:]
            elif "<think>".startswith(pending) or "</think>".startswith(pending):
                break
            else:
                if not thinking:
                    yield "<"
                pending = tail
    if thinking:
        raise RenderStreamError("unfinished reasoning")
    if pending:
        yield pending


def read_render(response, cancel_event, on_delta=None):
    """Require a terminal frame. Never promote a partial table to success."""
    terminal = {}

    def pieces():
        for raw in response.iter_lines():
            if cancel_event.is_set():
                raise RenderCancelled("client disconnected during render")
            if not raw or not raw.strip():
                continue
            try:
                frame = json.loads(raw)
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
                return
        raise RenderStreamError("missing completion frame")

    parts = []
    try:
        response.raise_for_status()
        for delta in _visible_parts(pieces()):
            parts.append(delta)
            if on_delta is not None:
                try:
                    on_delta(delta)
                except Exception:
                    log.exception("render on_delta consumer failed")
                    on_delta = None
    finally:
        response.close()
    answer = "".join(parts).strip()
    if not answer:
        raise RenderStreamError("empty final answer")
    return answer, terminal
