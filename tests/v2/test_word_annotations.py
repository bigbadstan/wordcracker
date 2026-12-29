"""Online enrichment, legacy dictionary interoperability and failure paths."""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from unittest.mock import Mock, patch

import pytest
import requests

from scripts.v2 import word_annotations as online


@pytest.fixture
def dictionary(tmp_path, monkeypatch):
    # learning_tools still imports rag_tools by its legacy bare module name.
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    from scripts import learning_tools as legacy
    path = tmp_path / "word_dictionary.json"
    monkeypatch.setattr(legacy, "WORD_DICT_PATH", path)
    return path


def _response(value, **kw):
    response = Mock()
    response.json.return_value = {"response": json.dumps(value), **kw}
    return response


def test_context_can_neither_read_nor_overwrite_generic_entry(dictionary):
    from scripts.v2.tools.learning.enrich import enrich_word
    legacy = {"bank|ru": {"translation_ru": "банк", "pos": "noun"}}
    dictionary.write_text(json.dumps(legacy), encoding="utf-8")
    original = dictionary.read_bytes()
    with patch("requests.post", side_effect=[
        _response({"translation_ru": "берег", "pos": "noun"}),
        _response({"translation_ru": "крениться", "pos": "verb"}),
    ]) as post:
        bank = enrich_word("bank", contexts=["on the river bank"])
        verb = enrich_word("bank", pos_hint="verb")
        again = enrich_word("bank", contexts=["on the river bank"])
        plain = enrich_word("bank", contexts=[""], lemma_hint="bank")
        assert bank.ok and bank.data["translation_ru"] == "берег"
        assert verb.ok and verb.data["translation_ru"] == "крениться"
        assert again.data["translation_ru"] == "берег" and again.data["_cached"]
        assert plain.data["translation_ru"] == "банк" and plain.data["_cached"]
        assert dictionary.read_bytes() == original
        assert post.call_count == 2


def test_context_cache_distinguishes_model_language_and_lemma(dictionary, monkeypatch):
    with patch("requests.post", return_value=_response({"definition_en": "felt"})) as post:
        monkeypatch.setenv("WC_LLM_MODEL", "one")
        online.enrich_word("felt", lemma_hint="feel")
        online.enrich_word("felt", lemma_hint="feel", target_lang="fr")
        monkeypatch.setenv("WC_LLM_MODEL", "two")
        online.enrich_word("felt", lemma_hint="feel")
        online.enrich_word("felt", contexts=["a felt hat"])
        again = online.enrich_word("felt", contexts=["a felt hat"])
        assert post.call_count == 4
        assert again["_cached"] and not dictionary.exists()
        assert post.call_args.kwargs["json"]["think"] is False


@pytest.mark.parametrize("bad", [
    None, [], {}, "undefined", {"translation_ru": []},
    {"translation_ru": "банк", "proper_noun": "false"},
    {"word": "bench", "translation_ru": "лавка"},
    {"translation_ru": "банк", "archaic": 1},
])
def test_invalid_annotations_do_not_persist(dictionary, bad):
    with patch("requests.post", return_value=_response(bad)):
        assert "error" in online.enrich_word("bank")
    assert not dictionary.exists()


def test_incomplete_generation_does_not_replace_a_previous_answer(dictionary):
    dictionary.write_text('{"bank|ru":{"translation_ru":"old"}}', encoding="utf-8")
    bad = Mock()
    bad.json.side_effect = ValueError("invalid envelope")
    with patch("requests.post", side_effect=[
        _response({"translation_ru": "new"}, done_reason="length"),
        bad, requests.Timeout(),
    ]):
        for _ in range(3):
            assert "error" in online.enrich_word("bank", force_refresh=True)
        assert online.enrich_word("bank")["translation_ru"] == "old"


def test_bad_dictionary_preserved_even_when_lookup_succeeds(dictionary):
    dictionary.write_bytes(b'{"previous":')
    with patch("requests.post", return_value=_response({"translation_ru": "банк"})):
        assert online.enrich_word("bank")["translation_ru"] == "банк"
    assert dictionary.read_bytes() == b'{"previous":'


def test_no_raw_reasoning_directives_or_invented_etymology_in_generic_cache(dictionary):
    from scripts import learning_tools as legacy
    with patch("requests.post", return_value=_response({
        "translation_ru": "берег", "_render_note": "unsafe",
        "reasoning_content": "not for display", "etymology": "fake",
    })):
        online.enrich_word("bank")
    assert legacy._load_word_dict() == {
        "bank|ru": {"translation_ru": "берег", "word": "bank"}}


def test_concurrent_lookups_merge_without_lost_updates(dictionary):
    words = ("bank", "orange", "foot", "lamp")
    barrier = Barrier(len(words), timeout=10)

    def simultaneous_generation(*args, **kwargs):
        barrier.wait()
        return _response({"pos": "noun", "definition_en": "a sample"})

    with patch("requests.post", side_effect=simultaneous_generation), \
            ThreadPoolExecutor(max_workers=len(words)) as pool:
        results = list(pool.map(online.enrich_word, words))
    assert all("error" not in result for result in results)
    assert set(json.loads(dictionary.read_text(encoding="utf-8"))) == {
        f"{word}|ru" for word in words}


def test_atomic_replace_failure_leaves_original_and_no_temp_files(dictionary):
    dictionary.write_text("{}", encoding="utf-8")
    with patch.object(Path, "replace", side_effect=OSError("read only")):
        with pytest.raises(OSError):
            online._atomic_word_json(dictionary, {"new": {}})
    assert dictionary.read_bytes() == b"{}"
    assert list(dictionary.parent.iterdir()) == [dictionary]
