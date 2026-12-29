"""Wordcracker v2 lexical annotations in the legacy V1EnrichWord shape.

Both entry points use the same validated provider in learning_tools.
These filesystem/schema helpers have no dependency on the corpus tools.
"""
from __future__ import annotations

import json
import os
import tempfile
import threading
from pathlib import Path


def _atomic_word_json(path: Path, data: dict | list[str]) -> None:
    """Publish complete UTF-8 documents; don't damage the previous file on error."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, mode="w",
                                         encoding="utf-8", delete=False) as f:
            tmp = Path(f.name)
            json.dump(data, f, ensure_ascii=False, allow_nan=False, indent=2)
        if path.exists():
            tmp.chmod(path.stat().st_mode & 0o777)
        tmp.replace(path)
        tmp = None
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


_WORD_WRITE_LOCK = threading.Lock()


def _save_word_dict(path: Path, updates: dict) -> None:
    """Merge only changed keys. Chat and API share a bind-mounted dictionary.

    Lock a stable sibling, not the inode replaced on every write. Reload
    under lock, after inference, so concurrent enrichments can't be lost.
    Never replace damaged JSON with a one-word dictionary.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with _WORD_WRITE_LOCK, path.with_suffix(".lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        # Closing the handle releases the OS lock, including on exceptions.
        current = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        if not isinstance(current, dict):
            raise ValueError("invalid word dictionary")
        current.update(updates)
        _atomic_word_json(path, current)


_LEXICAL_FIELDS = frozenset({
    "word", "lemma", "pos", "ipa", "cefr_estimate", "archaic_note",
    "definition_en", "definition", "example_sentence", "translation",
})


def _valid_annotation(info, word: str, target_lang: str) -> bool:
    """Reject schema drift before it can poison offline POS/name filters."""
    if not isinstance(info, dict) or "error" in info:
        return False
    for field in ("proper_noun", "archaic"):
        if field in info and not isinstance(info[field], bool):
            return False
    translation = f"translation_{target_lang}"
    for field in _LEXICAL_FIELDS | {translation, "_render_note"}:
        if field in info and not isinstance(info[field], str):
            return False
    if info.get("word") and info["word"].casefold() != word.casefold():
        return False
    return info.get("proper_noun") is True or any(
        info.get(field, "").strip()
        for field in (translation, "translation", "definition_en", "definition")
    )


def enrich_word(word: str, contexts: list[str] | None = None,
                target_lang: str = "ru", lemma_hint: str = "",
                pos_hint: str = "", force_refresh: bool = False) -> dict:
    """Enrich a word without mixing senses across books or parts of speech."""
    from scripts.learning_tools import enrich_word as annotate
    return annotate(word, contexts, target_lang, lemma_hint, pos_hint, force_refresh)
