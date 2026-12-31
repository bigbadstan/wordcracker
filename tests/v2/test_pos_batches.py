"""One model per worker. One independent document per candidate word."""
import sys
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from scripts import rag_tools as rt


class Model:
    def pipe(self, words, batch_size):
        assert batch_size == 128
        for w in words:
            yield [SimpleNamespace(pos_="ADJ" if w == "red" else "NOUN")] if w else []


def test_concurrent_lists_share_only_the_tagger(monkeypatch):
    loads = []

    def load(name, disable):
        loads.append(name)
        assert disable == ["ner", "parser", "lemmatizer"]
        return Model()

    monkeypatch.setitem(sys.modules, "spacy", SimpleNamespace(load=load))
    monkeypatch.setattr(rt, "_POS_MODEL", None)
    assert rt._spacy_pos_tags([]) == {} and not loads
    with ThreadPoolExecutor(3) as pool:
        first, second, third = pool.map(rt._spacy_pos_tags, [
            ["red", "red", "sea", ""], ["sun", "red"], ["sky"] * 400])
    assert loads == ["en_core_web_sm"]
    assert first == {"red": "ADJ", "sea": "NOUN", "": ""}
    assert second == {"sun": "NOUN", "red": "ADJ"}
    assert third == {"sky": "NOUN"}


def test_loading_is_retryable_and_preserves_deadlines(monkeypatch):
    errors = [TimeoutError(), OSError()]

    def load(*args, **kwargs):
        if errors:
            raise errors.pop()
        return Model()

    monkeypatch.setitem(sys.modules, "spacy", SimpleNamespace(load=load))
    monkeypatch.setattr(rt, "_POS_MODEL", None)
    assert rt._spacy_pos_tags(["red"]) == {"red": ""}
    with pytest.raises(TimeoutError):
        rt._spacy_pos_tags(["red"])
    assert rt._spacy_pos_tags(["red"]) == {"red": "ADJ"}
