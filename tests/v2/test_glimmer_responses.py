"""Offline reproductions of reasoning-budget, cache and verifier failures."""
import json
from unittest.mock import Mock, patch

import pytest
import requests

from scripts.v2 import critic, tools  # noqa: F401  register plan tools
from scripts.v2.llm_response import final_text, json_object
from scripts.v2.planner import llm_intent, llm_planner


@pytest.fixture(autouse=True)
def isolated_caches(monkeypatch):
    monkeypatch.setattr(critic, "CRITIC_ENABLED", True)
    llm_intent._reset_cache_for_tests()
    llm_planner.reset_cache_for_tests()
    yield
    llm_intent._reset_cache_for_tests()
    llm_planner.reset_cache_for_tests()


def _response(content, **fields):
    resp = Mock()
    resp.json.return_value = {"message": {"content": content}, **fields}
    return resp


@pytest.mark.parametrize("fields", [
    {"done": False}, {"done_reason": "length"}, {"finish_reason": "length"},
    {"error": "model exhausted"}, {"truncated": True},
])
def test_explicit_failure_beats_valid_looking_payload(fields):
    content = '{"intent":"corpus_meta"}'
    assert final_text({"message": {"content": content}, **fields}) == ""
    assert final_text({"response": content, **fields}, generate=True) == ""


def test_thinking_is_never_the_answer():
    assert not final_text({"message": {"reasoning_content": "author_vocab"}})
    assert not final_text({"message": {"content": "<think>author_vocab"}})
    assert not final_text({"message": {"content": None}})
    text = '<think>{"intent":"author_vocab"}</think>\n{"intent":"book_vocab"}'
    assert json_object(final_text({"message": {"content": text}})) == {
        "intent": "book_vocab"}
    assert final_text({"response": text}, generate=True) == '{"intent":"book_vocab"}'


@pytest.mark.parametrize("bad", [
    None, "null", "[]", '[{"intent":"corpus_meta"}]',
    '{"intent":"corpus_meta"} {"intent":"author_vocab"}',
    '{"intent":"corpus_meta","intent":"author_vocab"}',
    '{"intent":"corpus_meta","year_from":NaN}', '<think>{"intent":"corpus_meta"}',
])
def test_ambiguous_or_malformed_json_is_not_a_plan(bad):
    assert json_object(bad) is None


def test_intent_follow_up_cannot_reuse_a_different_conversations_author():
    responses = [_response(json.dumps({"intent": "author_metadata", "author": name}))
                 for name in ("Dickens", "Wilde")]
    with patch("requests.post", side_effect=responses) as post:
        for name in ("Dickens", "Wilde", "Dickens"):
            history = [{"role": "user", "content": f"Which works by {name}?"}]
            info = llm_intent.classify_and_extract("When was he born?", history)
            assert info["author"] == name
        assert post.call_count == 2


def test_short_classifier_distinguishes_long_inputs_and_prior_turns():
    prefix = "a" * 310
    with patch("requests.post", return_value=_response("author_metadata")) as post:
        for question, previous in [(prefix + "A", "x"), (prefix + "B", "x"),
                                   (prefix + "B", "y"), (prefix + "B", "y")]:
            llm_intent.classify_with_llm(question, [{"role": "user", "content": previous}])
        assert post.call_count == 3


@pytest.mark.parametrize("label", [["author_vocab"], {"type": "author_vocab"}, 1, None])
def test_invalid_intent_type_does_not_raise_or_poison_cache(label):
    with patch("requests.post", side_effect=[
        _response(json.dumps({"intent": label})),
        _response('{"intent":"author_vocab"}', done_reason="length"),
        _response('{"intent":"corpus_meta"}'),
    ]):
        assert llm_intent.classify_and_extract("follow-up") is None
        assert llm_intent.classify_and_extract("follow-up") is None
        assert llm_intent.classify_and_extract("follow-up")["intent"] == "corpus_meta"


def test_planner_uses_full_table_and_keeps_cached_clarification():
    with patch.object(llm_planner, "_call_ollama", side_effect=[
        '{"clarify":"Dickens?"}', '{"clarify":"Wilde?"}',
    ]) as call:
        for name in ("Dickens", "Wilde", "Wilde"):
            history = [{"role": "assistant", "content": "x" * 200 + name}]
            result = llm_planner.plan_query("translate these", history=history)
            assert result.clarify == name + "?"
        assert call.call_count == 2


def test_planner_retries_truncated_plan_and_caches_an_isolated_copy():
    good = '{"steps":[{"id":"s1","tool":"resolve_book_title","args":{"query":"Emma"}}]}'
    with patch.object(llm_planner, "_system_prompt", return_value="test"), \
            patch("requests.post", side_effect=[
                _response('{"clarify":"bad"}', done_reason="length"),
                _response(good),
            ]) as post:
        first = llm_planner.plan_query("Find Emma")
        assert first.ok and first.attempts == 2
        assert post.call_args.kwargs["json"]["think"] is False
        first.plan.steps[0].args["query"] = "Beowulf"
        for _ in range(2):
            hit = llm_planner.plan_query("Find Emma")
            assert hit.plan.steps[0].args["query"] == "Emma"
            hit.plan.steps.clear()
        assert post.call_count == 2


@pytest.mark.parametrize("invalid", [
    {"clarify": None}, {"clarify": ["book?"]}, {"steps": [None]},
    {"steps": [{"args": []}]}, {"steps": [{"optional": "false"}]},
    {"steps": [{"needs": "s1"}]}, {"steps": [{}], "clarify": "which?"},
])
def test_planner_does_not_coerce_invalid_fields(invalid):
    assert llm_planner._parse_json(json.dumps(invalid)) is None


_DATA = [{"tool": "test", "ok": True, "data": {"word": "test"}}]
_CLEAN = dict(verified=True, unsupported_claims=[], missing_caveats=[], summary="OK")


@pytest.mark.parametrize("content", [
    None, "null", "[]", "{}", "broken", json.dumps(dict(_CLEAN, verified="false")),
    json.dumps(dict(_CLEAN, unsupported_claims="bad")),
    json.dumps(dict(_CLEAN, missing_caveats=[None])),
])
def test_malformed_verdict_never_publishes_verified(content):
    with patch("requests.post", return_value=_response(content, eval_count=444)):
        verdict = critic.review("answer", _DATA)
    assert verdict.public_verified is None
    assert verdict.status == "unavailable"
    assert verdict.eval_tokens == 444
    assert critic.annotate_answer("answer", verdict) == "answer"


def test_check_status_distinguishes_skip_failure_success_and_flag():
    bad_envelope = Mock()
    bad_envelope.json.side_effect = ValueError("broken response")
    flagged = dict(_CLEAN, unsupported_claims=["invented claim"])
    with patch("requests.post", side_effect=[
        requests.Timeout(), bad_envelope,
        _response(json.dumps(_CLEAN), done_reason="length"),
        _response(json.dumps(_CLEAN)), _response(json.dumps(flagged)),
    ]):
        skipped = critic.review("answer", [])
        assert skipped.status == "skipped" and skipped.public_verified is None
        for _ in range(3):
            unavailable = critic.review("answer", _DATA)
            assert unavailable.status == "unavailable"
            assert unavailable.public_verified is None
            assert unavailable.public_summary != skipped.public_summary
        assert critic.review("answer", _DATA).public_verified is True
        assert critic.review("answer", _DATA).public_verified is False


def test_intro_is_not_an_etymological_claim_but_invented_origins_are():
    from scripts.v2.rag_v2 import _intro_text
    intro = _intro_text()
    assert not critic.audit_etymology_claims(intro, []).has_issues()
    ability = "Слова: timeline по эпохам, polysemy, этимология через Wiktionary."
    mixed = ability + "\nэтимология garlic — от греческого krokos."
    report = critic.audit_etymology_claims(mixed, [])
    repaired = critic.suppress_etymology_claims(mixed, report)
    assert ability in repaired
    assert "krokos" not in repaired
