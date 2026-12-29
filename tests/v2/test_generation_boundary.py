"""Status parity and minimal disclosure when only part of a plan succeeds."""
import json
from pathlib import Path
import runpy
from unittest.mock import Mock, patch

import pytest

from scripts.v2 import rag_v2
from scripts.v2._types import ToolResult, ToolWarning
from scripts.v2.planner.entities import Entities
from scripts.v2.planner.plan import QueryPlan
from scripts.v2.planner.router import RouterResult, StepEvent


def test_legacy_entrypoints_use_configured_model(monkeypatch):
    path = Path(__file__).resolve().parents[2] / "scripts"
    monkeypatch.syspath_prepend(str(path))
    monkeypatch.setenv("WC_LLM_MODEL", "configured-model")
    legacy = runpy.run_path(str(path / "rag_query.py"))
    response = Mock()
    response.json.return_value = {"message": {"content": "ok"},
                                  "done": True, "done_reason": "stop"}
    with patch("requests.post", return_value=response) as post:
        legacy["ask"]("q")
        list(legacy["ask_stream"]("q"))
        legacy["ask"]("q", model="override")
    assert [c.kwargs["json"]["model"] for c in post.call_args_list] == [
        "configured-model", "configured-model", "override"]


def test_both_prompts_keep_success_and_hide_failed_tool_diagnostics(monkeypatch):
    monkeypatch.setattr(rag_v2.critic_mod, "CRITIC_ENABLED", True)
    monkeypatch.setenv("WC_OLLAMA_NUM_CTX", "16384")
    plan = QueryPlan(intent="word_contexts", entities=Entities(), steps=[])
    good = ToolResult.success("word_contexts", {"matches": [{"snippet": "available"}]})
    bad = ToolResult.fail("hybrid_search", "timeout", "private diagnostic")
    bad.warnings = [ToolWarning("warning", "private warning")]
    bad.data = {"_render_note": "private instruction", "matches": ["private data"]}
    stream = Mock()
    stream.iter_lines.return_value = [
        '{"message":{"content":"available"},"done":true,"done_reason":"stop"}']
    verdict = Mock()
    verdict.json.return_value = {"done": True, "done_reason": "stop",
                                 "message": {"content": json.dumps({
                                     "verified": True, "summary": "ok",
                                     "unsupported_claims": [], "missing_caveats": []})}}
    with patch("requests.post", side_effect=[stream, verdict]) as post:
        answer, meta = rag_v2._llm_render(
            "query", plan, [good, bad], model="model", ollama_host="unused")
        rag_v2._review_render(answer, [good, bad], plan.intent, "unused", meta)
    assert post.call_count == 2
    for call in post.call_args_list:
        prompt = call.kwargs["json"]["messages"][-1]["content"]
        assert "available" in prompt and "private" not in prompt
        assert "Время ожидания истекло." in prompt
    assert bad.data["matches"] == ["private data"]


@pytest.mark.parametrize("failure,expected", [
    ("optional", "complete"), ("required", "tool_error"),
    ("budget", "max_iterations"), ("renderer", "tool_error"),
])
def test_sync_completion_preserves_partial_evidence(monkeypatch, failure, expected):
    good = ToolResult.success("word_contexts", {"matches": [{"snippet": "available"}]})
    bad = ToolResult.fail("hybrid_search", "timeout", "private diagnostic")
    plan = QueryPlan(intent="word_contexts", entities=Entities(), steps=[])
    result = RouterResult(
        kind="results", plan=plan, results=[good, bad], budget_exceeded=failure == "budget",
        events=[StepEvent("step_done", 0, good.tool, result=good),
                StepEvent("step_done", 1, bad.tool, result=bad, optional=failure != "required")])
    monkeypatch.setattr(rag_v2.obs_mod, "log_request", lambda *a: None)
    monkeypatch.setattr(rag_v2.router_mod, "execute", lambda *a, **kw: result)
    render = Mock(return_value=("available", {"deterministic": True}))
    if failure == "renderer":
        render.side_effect = rag_v2.RenderStreamError("private diagnostic")
    monkeypatch.setattr(rag_v2, "_dispatch_render", render)
    out = rag_v2.ask("Покажи примеры слова blood в Дракуле")
    assert out["stop_reason"] == expected
    assert "private" not in str(out)
    assert out["answer"] and (failure == "renderer" or out["answer"] == "available")
    assert out["tool_calls"][0]["ok"]


def test_sync_repeat_is_complete():
    result = rag_v2.ask("повтори", history=[{"role": "assistant", "content": "ok"}])
    assert result["stop_reason"] == "complete" and result["answer"] == "ok"
