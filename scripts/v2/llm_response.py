"""Ollama and compatible bridge response contracts.

Set WC_LLM_PROFILE to a stable backend/template revision when reusing a
model alias. Profiles starting with "glimmer" require explicit done + stop.
Leave unset for older providers without completion flags.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
from collections.abc import Iterable, Iterator


def model_profile() -> str:
    return os.environ.get("WC_LLM_PROFILE", "").strip()


def prompt_key(model: str, user_message: str, *, host: str = "",
               history: list[dict] | None = None, output_format: object = None) -> str:
    """Keep distinct backends and prior turns separate even after summarization."""
    turns = [(m["role"], m["content"]) for m in history or []
             if isinstance(m, dict) and m.get("role") in ("user", "assistant")
             and isinstance(m.get("content"), str)]
    key = json.dumps([model_profile(), host, model, output_format, user_message, turns],
                     ensure_ascii=True, sort_keys=True)
    return hashlib.sha256(key.encode("ascii")).hexdigest()


def prior_excerpt(text: str, limit: int) -> str:
    """Retain trailing qualifiers within the prior-turn prompt allowance."""
    if len(text) <= limit:
        return text
    tail = limit // 2
    return text[:limit-tail-3] + " … " + text[-tail:]


def completed(body: object) -> bool:
    """Reject explicit failures, including contradictory completion flags."""
    if not isinstance(body, dict) or body.get("error") or body.get("truncated"):
        return False
    if model_profile().lower().startswith("glimmer"):
        if body.get("done") is not True or body.get("done_reason") != "stop":
            return False
        return body.get("finish_reason", "stop") == "stop"
    return body.get("done", True) is True and all(
        body.get(key) in (None, "", "stop", "eos", "end_turn")
        for key in ("done_reason", "finish_reason")
    )


class MalformedReasoning(ValueError):
    """An inline reasoning block cannot be separated from the answer."""


def visible_parts(pieces: Iterable[str]) -> Iterator[str]:
    """Hide split reasoning prefixes, rejecting nested and damaged markers."""
    pending = ""
    thinking = started = False
    for piece in pieces:
        pending += piece
        while pending:
            head, lt, tail = pending.partition("<")
            if head and not thinking:
                started = started or bool(head.strip())
                yield head
            pending = lt + tail
            if not lt:
                break
            tag = pending[:8].lower()
            if tag.startswith("<think>"):
                if thinking or started:
                    raise MalformedReasoning("unexpected reasoning")
                thinking = True
                pending = pending[7:]
            elif tag == "</think>":
                if not thinking:
                    raise MalformedReasoning("unmatched reasoning terminator")
                thinking = False
                pending = pending[8:]
            elif "<think>".startswith(tag) or "</think>".startswith(tag):
                break
            elif tag.startswith(("<think", "</think")):
                raise MalformedReasoning("malformed reasoning tag")
            else:
                if not thinking:
                    started = True
                    yield "<"
                pending = tail
    if thinking or pending.lower().startswith(("<th", "</th")):
        raise MalformedReasoning("unfinished reasoning")
    if pending:
        yield pending


def final_text(body: object, *, generate: bool = False) -> str:
    """Extract completed answer text. Never promote reasoning to an answer.

    Older bridges omit the completion flags. When present, failure or
    truncation takes precedence even over syntactically valid partial JSON.
    """
    if not completed(body):
        return ""
    if generate:
        content = body.get("response")
    else:
        message = body.get("message")
        content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, str):
        return ""
    try:
        return "".join(visible_parts([content])).strip()
    except MalformedReasoning:
        return ""


def _unique_fields(pairs: list[tuple]) -> dict:
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError("duplicate JSON field")
        obj[key] = value
    return obj


def _invalid_constant(value: str):
    raise ValueError("invalid JSON constant")


def _finite_float(value: str):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("non-finite number")
    return number


def strict_loads(text: str | bytes):
    return json.loads(text, object_pairs_hook=_unique_fields,
                      parse_constant=_invalid_constant, parse_float=_finite_float)


def response_body(response):
    """Decode the original envelope before duplicate fields can be lost."""
    raw = getattr(response, "content", None)
    if isinstance(raw, (str, bytes)):
        return strict_loads(raw)
    return response.json()  # Adapters exposing only a decoded body.


def json_object(text: object) -> dict | None:
    """Accept one object with an optional Markdown fence or short preamble.

    Never salvage an inner object from an array, an unfinished answer or
    a second competing model proposal.
    """
    if not isinstance(text, str):
        return None
    text = text.strip()
    if text.startswith("```"):
        match = re.fullmatch(r"`{3}(?:json)?\s*(.*?)\s*`{3}", text, re.I | re.S)
        if not match:
            return None
        text = match.group(1)
    start = text.find("{")
    if start < 0 or start > 120 or any(c in text[:start] for c in '[]"<>}'):
        return None
    try:
        result = strict_loads(text[start:])
    except (ValueError, RecursionError):
        return None
    return result if isinstance(result, dict) else None
