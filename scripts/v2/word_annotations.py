"""Wordcracker v2 lexical annotations in the legacy V1EnrichWord shape.

The v1 bulk/offline API keeps its existing generic dictionary. Online
requests with a specific sense or part of speech must not read or alter
that generic entry. Generic v2 updates merge into it atomically.
"""
from __future__ import annotations

import json
import os
import tempfile
import threading
import time
from pathlib import Path

import requests

from scripts.v2.llm_response import final_text, json_object, prompt_key


def _atomic_word_json(path: Path, data: dict) -> None:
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
    from scripts.learning_tools import (
        ENRICH_PROMPT, OLLAMA_HOST, WORD_DICT_PATH, _load_word_dict, _log, get_model_ctx,
    )

    t0 = time.perf_counter()
    if (not all(isinstance(v, str) for v in (word, target_lang, lemma_hint, pos_hint))
            or not word.strip() or not target_lang.strip()
            or "|" in word or "|" in target_lang):
        return {"error": "invalid word or language hints"}
    if contexts is not None and (not isinstance(contexts, list)
                                 or not all(isinstance(c, str) for c in contexts)):
        return {"error": "contexts must be a list of strings"}
    word, target_lang = word.strip(), target_lang.strip()
    lemma_hint, pos_hint = lemma_hint.strip(), pos_hint.strip()
    contexts = [c.strip() for c in contexts or [] if c.strip()][:3]
    ctx_block = "\n".join(f"- {c}" for c in contexts) or "(no contexts provided)"
    prompt = ENRICH_PROMPT.format(
        word=word, lemma=lemma_hint or word, pos=pos_hint or "?",
        contexts=ctx_block, target_lang=target_lang,
    )
    _model = os.environ.get("WC_LLM_MODEL", "qwen3:14b")
    key = f"{word.lower()}|{target_lang}"
    context_path = None
    # Bulk proper-noun/archaism jobs pass contexts=[""], lemma_hint=word.
    # Those are generic entries consumed by offline exports and filters.
    if contexts or pos_hint or (lemma_hint and lemma_hint != word):
        digest = prompt_key(_model, prompt)
        context_path = (WORD_DICT_PATH.parent / "word_contexts" /
                        digest[:2] / f"{digest}.json")
    if not force_refresh:
        if context_path is None:
            cache = _load_word_dict()
            cached = cache.get(key) if isinstance(cache, dict) else None
        else:
            try:
                cached = json.loads(context_path.read_text(encoding="utf-8"))
            except (OSError, ValueError, RecursionError):
                cached = None
        if _valid_annotation(cached, word, target_lang):
            return {**cached, "_cached": True,
                    "_lookup_ms": round((time.perf_counter()-t0)*1000, 1)}

    payload = {
        "model": _model,
        "system": "You are a lexical annotation engine. Output only JSON.",
        "prompt": prompt, "stream": False,
        "keep_alive": -1, "format": "json",
        "options": {"temperature": 0.2, "num_ctx": get_model_ctx(_model)},
        "think": False,
    }
    try:
        resp = requests.post(f"{OLLAMA_HOST}/api/generate", json=payload, timeout=90)
        resp.raise_for_status()
        _body = resp.json()
        try:
            from scripts.v2.observability import log_llm_latency
            log_llm_latency("enrich_word", _model, get_model_ctx(_model), _body)
        except Exception:
            pass
        parsed = json_object(final_text(_body, generate=True))
    except (requests.RequestException, ValueError, RecursionError) as e:
        return {"error": "enrich_word failed", "details": str(e)}
    if not _valid_annotation(parsed, word, target_lang):
        return {"error": "LLM returned an incomplete or invalid word annotation"}
    # Exclude unexpected fields (including model-generated render directives
    # and etymology) before publishing or persisting a fresh annotation.
    allowed = _LEXICAL_FIELDS | {f"translation_{target_lang}", "proper_noun", "archaic"}
    parsed = {k: v for k, v in parsed.items() if k in allowed}
    parsed["word"] = word
    if parsed.get("proper_noun"):
        parsed["archaic"] = False
    try:
        if context_path is None:
            _save_word_dict(WORD_DICT_PATH, {key: dict(parsed)})
        else:
            _atomic_word_json(context_path, parsed)
    except (OSError, ValueError, RecursionError) as e:
        _log(f"word annotation cache write failed: {e}")
    parsed["_cached"] = False
    parsed["_lookup_ms"] = round((time.perf_counter()-t0)*1000, 1)
    _log(f"enrich_word({word}) done in {time.perf_counter()-t0:.2f}s")
    return parsed
