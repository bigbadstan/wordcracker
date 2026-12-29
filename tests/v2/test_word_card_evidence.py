"""Only literal snippets and word-specific data may populate the word card."""
from unittest.mock import patch

import pytest

from scripts.v2 import critic, rag_v2
from scripts.v2._types import ToolResult
from scripts.v2.evidence_render import render_evidence
from scripts.v2.planner import entities, plan
from scripts.v2.tools.learning.enrich import enrich_word
from scripts.v2.tools.words.etymology import word_etymology

Q = 'что значит "ajar"'


def _bundle():
    p = plan.build("word_contexts", entities.extract(Q))
    search, annotation, etym = p.steps
    rows = [{"snippet": "The door stood ajar.", "title": "First"},
            {"snippet": "The door stood ajar.", "title": "Duplicate"},
            {"snippet": "Some unrelated ajarword.", "title": "Wrong"},
            {"snippet": "She left the gate AJAR.", "title": "Second"}]
    search = ToolResult.success(search.tool, {"query": "ajar", "matches": rows}, query=search.args)
    raw = {"word": "ajar", "translation_ru": "приоткрытый", "definition_en": "Slightly open.",
           "ipa": "/əˈdʒɑː/", "pos": "ADJ", "example_sentence": "FORGED", "family_chain": ["FORGED"]}
    with patch("scripts.v2.word_annotations.enrich_word", return_value=raw):
        info = enrich_word(**annotation.args)
    with patch("scripts.rag_tools.word_etymology", return_value={
            "word": "ajar", "family_chain": ["old_english"], "primary_family": "germanic"}):
        origin = word_etymology(**etym.args)
    return p, [search, info, origin]


@pytest.mark.parametrize("question", [Q, "What does ajar mean?"])
def test_complete_bundle_is_fully_local_and_attributed(question):
    p, results = _bundle()
    text, meta = rag_v2._dispatch_render(question, p, results, model="", ollama_host="")
    assert meta["deterministic"]
    if question == Q:
        assert "Определение" in text and "(перевод сгенерирован моделью, не словарём)" in text
    else:
        assert "Definition" in text and "model-generated" in text
    for value in ("приоткрытый", "Slightly open.", "/əˈdʒɑː/", "ADJ", "old english", "germanic",
                  "> The door stood ajar.", "> She left the gate AJAR.", "First", "Second"):
        assert value in text
    assert all(v not in text for v in ("FORGED", "Wrong", "Duplicate"))
    records = [r.to_dict() for r in results]
    assert not critic.audit_etymology_claims(text, records).has_issues()
    assert not critic.audit_example_quotes(text, records).has_issues()


def test_mismatched_facets_and_names_never_leak():
    p, results = _bundle()
    results[2].data["word"] = "garlic"
    results[1].data.update(propn_gate="toponym", example_sentence="FORGED", family_chain=["FORGED"])
    text = render_evidence(p, results, question=Q)
    assert "имя собственное (вероятно топоним/персонаж)" in text
    assert "Этимологии этого слова в данных корпуса нет" in text
    assert all(v not in text for v in ("приоткрытый", "Slightly open.", "germanic", "FORGED"))
    results[1].data["word"] = "other"
    assert "имя собственное" not in render_evidence(p, results, question=Q)
    results[0].data["query"] = "other"
    assert "подтвердить" in render_evidence(p, results, question=Q)


def test_unknown_and_failed_etymology_never_justify_a_model_guess():
    p, results = _bundle()
    results[2] = ToolResult.fail("word_etymology", "not_found", "FORGED")
    text = render_evidence(p, results, question=Q)
    assert "Этимологии этого слова в данных корпуса нет" in text and "Slightly open." in text
    results[0].data["matches"] = [{"snippet": "Ajarword was never there"}]
    assert "подтвердить" in render_evidence(p, results, question=Q)
