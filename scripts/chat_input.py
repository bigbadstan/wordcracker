"""Shared input contract for the standalone chat and the web API."""
import json

MAX_HISTORY_TURNS = 50
MAX_HISTORY_BYTES = 64 * 1024
MAX_QUESTION_CHARS = 4000


def clean_text(value):
    if not isinstance(value, str):
        return ""
    return "".join(c for c in value if c in "\n\t" or
                   (ord(c) >= 32 and not 0xD800 <= ord(c) <= 0xDFFF)).strip()


def clean_history(history):
    """Bound the most recent suffix and accept only actual conversation turns."""
    if not isinstance(history, list):
        return []
    kept = []
    size = 2
    for item in reversed(history):
        if len(kept) == MAX_HISTORY_TURNS:
            break
        if not isinstance(item, dict) or item.get("role") not in ("assistant", "user"):
            continue
        content = clean_text(item.get("content"))
        if not content:
            continue
        turn = {"role": item["role"], "content": content}
        size += len(json.dumps(turn, ensure_ascii=False).encode("utf-8"))
        if kept:
            size += 2  # comma and space between JSON array elements
        if size > MAX_HISTORY_BYTES:
            break
        kept.append(turn)
    return list(reversed(kept))
