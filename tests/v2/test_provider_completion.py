"""Completion, cache and evidence boundaries, using only synthetic responses."""
import json
from pathlib import Path
from threading import Event
from unittest.mock import Mock, patch

import pytest
import requests

from scripts.v2 import critic, word_annotations
from scripts.v2.llm_response import final_text
from scripts.v2.planner import llm_intent, llm_planner
from scripts.v2.render_stream import RenderStreamError, read_render


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    monkeypatch.setenv("WC_LLM_PROFILE", "glimmer-a")
    monkeypatch.setattr(critic, "CRITIC_ENABLED", True)
    llm_intent._reset_cache_for_tests()
    llm_planner.reset_cache_for_tests()
    yield
    llm_intent._reset_cache_for_tests()
    llm_planner.reset_cache_for_tests()


def response(content, **fields):
    out = Mock()
    out.json.return_value = {
        "message": {"content": content}, "response": content,
        "done": True, "done_reason": "stop", **fields,
    }
    return out


@pytest.mark.parametrize("fields", [{}, {"done": True}, {"done_reason": "stop"},
                                    {"done": True, "done_reason": "eos"}])
def test_strict_completion_requires_positive_terminal_status(fields, monkeypatch):
    body = {"message": {"content": "draft"}, "response": "draft", **fields}
    assert not final_text(body)
    assert not final_text(body, generate=True)
    monkeypatch.delenv("WC_LLM_PROFILE")
    assert final_text(body) == "draft"  # older providers


@pytest.mark.parametrize("text", [
    "<think>hidden<think>more</think>not an answer",
    "<THINK>unfinished", "visible<thi", "visible</thin", "<think blocked",
])
def test_malformed_reasoning_is_rejected_in_both_modes(text):
    body = response(text).json()
    assert not final_text(body)
    stream = Mock()
    stream.iter_lines.return_value = [json.dumps(body)]
    with pytest.raises(RenderStreamError):
        read_render(stream, Event())
    stream.close.assert_called_once()


def test_case_insensitive_tags_do_not_leak_to_deltas():
    text = "<ThInK>internal</ThiNk>Answer"
    assert final_text(response(text).json()) == "Answer"
    stream, deltas = Mock(), []
    stream.iter_lines.return_value = [
        *(json.dumps({"message": {"content": c}}) for c in text),
        '{"done":true,"done_reason":"stop"}',
    ]
    assert read_render(stream, Event(), deltas.append)[0] == "Answer"
    assert "".join(deltas) == "Answer"


@pytest.mark.parametrize("ending", [
    ['{"done":true}'],
    ['{"done":false,"done":true,"done_reason":"stop"}'],
    ['{"done":true,"done_reason":"stop","eval_count":NaN}'],
    ['{"done":true,"done_reason":"stop"}', '{"error":"late failure"}'],
    ['{"done":true,"done_reason":"stop"}'] * 2,
])
def test_missing_reason_duplicate_fields_and_late_failure(ending):
    stream = Mock()
    stream.iter_lines.return_value = ['{"message":{"content":"draft"}}', *ending]
    with pytest.raises(RenderStreamError):
        read_render(stream, Event())
    stream.close.assert_called_once()


def test_profiles_separate_cached_plans_and_intents(monkeypatch):
    with patch("requests.post", side_effect=[
            response('{"intent":"book_lookup"}'), response('{"clarify":"Book?"}'),
            response('{"intent":"author_vocab"}'), response('{"clarify":"Author?"}'),
    ]) as post:
        for profile, expected, clarify in [
                ("glimmer-a", "book_lookup", "Book?"),
                ("glimmer-b", "author_vocab", "Author?"),
                ("glimmer-a", "book_lookup", "Book?")]:
            monkeypatch.setenv("WC_LLM_PROFILE", profile)
            assert llm_intent.classify_and_extract("query")["intent"] == expected
            assert llm_planner.plan_query("query").clarify == clarify
        assert post.call_count == 4


def test_different_history_tails_remain_distinct_in_both_prompts():
    with patch("requests.post", return_value=response('{"intent":"book_lookup"}')) as post, \
            patch.object(llm_planner, "_call_ollama", return_value='{"clarify":"Book?"}') as plan:
        for level in ("B1", "C1"):
            history = [{"role": "user", "content": "x" * 500 + level}]
            llm_intent.classify_and_extract("query", history)
            llm_planner.plan_query("query", history=history)
            assert level in post.call_args.kwargs["json"]["messages"][-1]["content"]
            assert level in plan.call_args.args[0]
        assert post.call_count == plan.call_count == 2


@pytest.fixture
def legacy(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    from scripts import learning_tools
    monkeypatch.setattr(learning_tools, "WORD_DICT_PATH", tmp_path / "dict.json")
    return learning_tools


def test_translation_rejects_partial_answers_and_hides_thinking(legacy, capsys):
    from scripts import rag_tools
    with patch("requests.post", side_effect=[
            response("cut", done_reason="length"),
            response("<think>internal</think>Jeeves")]):
        assert rag_tools._maybe_translate("Дживс") == "Дживс"
        assert rag_tools._maybe_translate("Дживс") == "Jeeves"
    assert "internal" not in capsys.readouterr().err


@pytest.mark.parametrize("text,reason", [
    ('{"translation_ru":"cut"}', "length"), ('{"translation_ru":1}', "stop"),
    ('<think>internal', "stop"),
])
def test_legacy_enrichment_rejects_incomplete_or_invalid_results(legacy, text, reason):
    with patch("requests.post", return_value=response(text, done_reason=reason)):
        out = legacy.enrich_word("sample")
    assert "error" in out
    assert "internal" not in str(out)
    assert not legacy.WORD_DICT_PATH.exists()


@pytest.mark.parametrize("contexts", [None, ["the river bank"]])
def test_profiled_annotations_cannot_reuse_legacy_or_other_profile(legacy, monkeypatch, contexts):
    legacy.WORD_DICT_PATH.write_text('{"bank|ru":{"translation_ru":"old"}}')
    original = legacy.WORD_DICT_PATH.read_bytes()
    with patch("requests.post", side_effect=[
            response('{"translation_ru":"a"}'), response('{"translation_ru":"b"}')]) as post:
        for profile in ("a", "b", "a"):
            monkeypatch.setenv("WC_LLM_PROFILE", f"glimmer-{profile}")
            out = word_annotations.enrich_word("bank", contexts=contexts)
            assert out["translation_ru"] == profile
        assert post.call_count == 2
    assert legacy.WORD_DICT_PATH.read_bytes() == original


def test_legacy_agent_does_not_run_truncated_tool_calls(legacy):
    from scripts import rag_query
    result = response("draft", done_reason="length")
    result.json()["message"]["tool_calls"] = [{"function": {"name": "lookup"}}]
    with patch("requests.post", return_value=result), patch.object(rag_query, "_execute_tool") as tool:
        events = list(rag_query.ask_stream("sample"))
        assert events[-1]["event"] == "error"
        assert "draft" not in str(events)
        assert rag_query.ask("sample").get("error")
        tool.assert_not_called()


_CLEAN = '{"verified":true,"unsupported_claims":[],"missing_caveats":[],"summary":"ok"}'


def test_critic_gets_the_full_answer_and_all_rows_when_they_fit(monkeypatch):
    monkeypatch.setenv("WC_OLLAMA_NUM_CTX", "16384")
    rows = [{"word": f"term-{i}", "count": i} for i in range(25)]
    answer = "я" * 3200 + "tail"
    with patch("requests.post", return_value=response(_CLEAN)) as post:
        result = critic.review(answer, [{"tool": "test", "data": {"rows": rows}}])
        payload = post.call_args.kwargs["json"]["messages"][-1]["content"]
        assert answer in payload and "term-24" in payload and '"count": 24' in payload
        assert result.public_verified is True


def test_critic_cannot_verify_an_over_budget_answer(monkeypatch):
    monkeypatch.setenv("WC_OLLAMA_NUM_CTX", "4096")
    with patch("requests.post", return_value=response(_CLEAN)) as post:
        result = critic.review("я" * 30000, [{"tool": "test", "data": {"count": 1}}])
        assert result.status == "inconclusive" and result.public_verified is None
        post.assert_not_called()


@pytest.mark.parametrize("claim", [
    "PG345 has 42 downloads instead of 10", "PG34 is absent", "PG999 is absent",
    "PG345 and PG111 missing", "PG123 missing",
])
def test_single_entity_or_query_is_not_proof_of_an_entire_claim(claim):
    records = [
        {"data": {"rows": [{"id": "PG345", "downloads": 10}, {"id": "PG222", "downloads": 42}]},
         "query": {"id": "PG999"}},
        {"ok": False, "data": {"id": "PG123"}},
    ]
    assert critic.filter_claims_with_data_evidence([claim], records) == ([claim], [])


def test_conflicting_sync_envelope_cannot_verify():
    out = requests.Response()
    out.status_code = 200
    out._content = ('{"done":false,"done":true,"done_reason":"stop","message":{"content":'
                    + json.dumps(_CLEAN) + '}}').encode()
    with patch("requests.post", return_value=out):
        verdict = critic.review("answer", [{"data": {"count": 1}}])
        assert verdict.status == "unavailable" and verdict.public_verified is None


def test_failed_tools_are_not_evidence_for_verified_answer():
    with patch("requests.post", return_value=response(_CLEAN)) as post:
        verdict = critic.review("answer", [{"ok": False, "data": None}])
        assert verdict.public_verified is None
        post.assert_not_called()


@pytest.mark.parametrize("extra", [
    {"next_steps": 123}, {"expected_cost": []}, {"intent_hint": {}},
    {"steps": [{"tool": "lookup", "args": {}, "arguments": {"id": 4}}]},
    {"steps": [{"tool": "lookup", "id": False}]},
])
def test_malformed_plans_are_rejected_before_coercion(extra):
    raw = json.dumps({"steps": [{"tool": "lookup"}], **extra})
    assert llm_planner._parse_json(raw) is None


@pytest.mark.parametrize("fields", [
    {"author": ["A", "B"]}, {"country": ["GB"]}, {"country": "invalid"},
    {"year_from": 1850.99}, {"year_from": 1950, "year_to": 1900},
    {"intent": "book_lookup author_vocab"},
])
def test_malformed_scope_cannot_be_cached_as_unfiltered(fields):
    invalid = response(json.dumps({"intent": "book_lookup", **fields}))
    valid = response('{"intent":"book_lookup","country":"GB"}')
    with patch("requests.post", side_effect=[invalid, valid]):
        assert llm_intent.classify_and_extract("probe") is None
        assert llm_intent.classify_and_extract("probe")["country"] == "GB"


def test_legacy_tool_batch_is_validated_before_dispatch(legacy):
    from scripts import rag_query
    broken = response("")
    broken.json()["message"]["tool_calls"] = [
        {"function": {"name": "lookup", "arguments": "{}"}},
        {"function": {"name": "lookup", "arguments": '{"id":'}},
    ]
    with patch("requests.post", return_value=broken), patch.object(rag_query, "_execute_tool") as tool:
        assert list(rag_query.ask_stream("query"))[-1]["event"] == "error"
        tool.assert_not_called()
    clean = response("")
    clean.json()["message"]["tool_calls"] = [
        {"function": {"name": "lookup", "arguments": '{"id":"PG1"}'}}]
    with patch("requests.post", side_effect=[clean, response("done")]), \
            patch.object(rag_query, "_execute_tool", return_value={}) as tool:
        assert rag_query.ask("query")["answer"] == "done"
        tool.assert_called_once_with("lookup", {"id": "PG1"})
