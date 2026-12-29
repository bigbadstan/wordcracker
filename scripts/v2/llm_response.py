"""Non-streaming Ollama and compatible bridge response contracts."""
from __future__ import annotations

import hashlib
import json
import re


def prompt_key(model: str, user_message: str) -> str:
    """Keep cache keys bounded without losing case, question tails or history."""
    return hashlib.sha256(
        (model + "\0" + user_message).encode("utf-8", errors="surrogatepass")
    ).hexdigest()


def final_text(body: object, *, generate: bool = False) -> str:
    """Extract completed answer text. Never promote reasoning to an answer.

    Older bridges omit the completion flags. When present, failure or
    truncation takes precedence even over syntactically valid partial JSON.
    """
    if not isinstance(body, dict) or body.get("error") or body.get("truncated"):
        return ""
    if body.get("done", True) is not True:
        return ""
    for key in ("done_reason", "finish_reason"):
        if body.get(key) not in (None, "", "stop", "eos", "end_turn"):
            return ""
    if generate:
        content = body.get("response")
    else:
        message = body.get("message")
        content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, str):
        return ""
    content = content.strip()
    # Some templates embed a reasoning prefix in content instead of returning
    # a separate reasoning_content field. An unfinished one has no answer.
    while content.startswith("<think>"):
        _, closed, content = content.partition("</think>")
        if not closed:
            return ""
        content = content.strip()
    if "<think>" in content or "</think>" in content:
        return ""
    return content


def _unique_fields(pairs: list[tuple]) -> dict:
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError("duplicate JSON field")
        obj[key] = value
    return obj


def _invalid_constant(value: str):
    raise ValueError("invalid JSON constant")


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
        result = json.loads(text[start:], object_pairs_hook=_unique_fields,
                            parse_constant=_invalid_constant)
    except (ValueError, RecursionError):
        return None
    return result if isinstance(result, dict) else None
