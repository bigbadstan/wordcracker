"""Synthetic transport fixtures. No live service or corpus required."""
import io
import json

import pytest

from scripts import api_loop, chat_input
from scripts.v2 import rag_v2
from scripts.v2._types import ToolResult


def _run(monkeypatch, *events):
    def stream(*args, **kwargs):
        yield from events
    monkeypatch.setattr(rag_v2, "ask_stream", stream)
    return list(api_loop.stream_answer("test"))


@pytest.mark.parametrize("tool", ["top_books_by_downloads", "top_books_by_recency"])
def test_missing_author_is_not_a_nonfinite_number(monkeypatch, tool):
    from scripts import rag_tools
    from scripts.v2.tools.books import top_books
    row = {"id": "PG123", "title": "Example", "author": float("nan"), "downloads": 7}
    monkeypatch.setattr(rag_tools, tool, lambda **kw: {"top": [row]})
    result = getattr(top_books, tool)()
    assert result.ok and result.data["top"][0]["author"] is None
    json.dumps(result.data, allow_nan=False)
    if tool == "top_books_by_recency":
        assert result.view.payload["rows"][0]["pg_id"] == "PG123"


@pytest.mark.parametrize("stream", [False, True])
def test_both_chat_paths_return_strict_json(monkeypatch, stream):
    from scripts import chat_server
    handler = object.__new__(chat_server.Handler)
    handler.wfile = io.BytesIO()
    handler.send_response = handler.send_header = handler.end_headers = lambda *_: None
    handler.path = "/api/chat/stream" if stream else "/api/chat"
    handler._read_payload_capped = lambda: ({"question": "test"}, None)
    response = {"tool_calls": [{"args": {"value": float("nan")}}], "answer": "NaN",
                "iterations": 1, "elapsed_sec": 0}
    monkeypatch.setattr(chat_server._READY, "is_set", lambda: True)
    monkeypatch.setattr(chat_server, "ask", lambda *a, **kw: response)
    monkeypatch.setattr(chat_server, "ask_stream", lambda *a, **kw: iter([
        {"event": "answer", "text": "NaN"}, {"event": "done", **response}]))
    handler.do_POST()
    payload = handler.wfile.getvalue().decode()
    if stream:
        payload = [line[6:] for line in payload.splitlines() if line.startswith("data: ")][-1]
    body = json.loads(payload, parse_constant=pytest.fail)
    assert body["tool_calls"][0]["args"]["value"] is None and body["answer"] == "NaN"


@pytest.mark.parametrize("extra", [[], [{"event": "error", "message": "internal details"}],
                                    [{"event": "answer", "text": "  "}]])
def test_done_cannot_promote_a_draft(monkeypatch, extra):
    events = _run(monkeypatch, {"event": "render_token", "delta": "draft"},
                  *extra, {"event": "done"})
    assert events[-1]["data"]["stop_reason"] == "tool_error"
    assert events[-1]["data"]["answer_md"] == ""
    assert "internal details" not in str(events)


def test_internal_thinking_is_not_a_public_event(monkeypatch):
    events = _run(monkeypatch, {"event": "thinking", "delta": "private thought"},
                  {"event": "answer", "text": "answer"}, {"event": "done"})
    assert "private thought" not in str(events)


def test_optional_timeout_keeps_authoritative_answer(monkeypatch):
    events = _run(monkeypatch, {"event": "tool_result", "name": "primary", "ok": True},
                  {"event": "tool_result", "name": "extra", "optional": True, "ok": False},
                  {"event": "answer", "text": "partial"}, {"event": "done"})
    assert events[-1]["data"]["stop_reason"] == "complete"
    assert events[-1]["data"]["answer_md"] == "partial"
    assert events[1]["data"]["ok"] is False


def test_v4_tool_optional_flag_follows_sorted_step(monkeypatch):
    from scripts.v2.planner import plan_spec, router
    spec = plan_spec.PlanSpec(steps=[
        plan_spec.PlanStepSpec(id="second", tool="read", needs=["first"], args={}, optional=True),
        plan_spec.PlanStepSpec(id="first", tool="lookup", args={}),
    ])
    monkeypatch.setattr(router, "dispatch", lambda name, *_a, **_kw: ToolResult.success(name, {}))
    events = router.execute(spec).events
    assert [(e.tool, e.optional) for e in events if e.kind == "step_done"] == [
        ("lookup", False), ("read", True)]


def test_api_does_not_expose_tool_exception(monkeypatch):
    from scripts.v2 import tool_registry
    from scripts.v2.planner import llm_planner
    monkeypatch.setattr(llm_planner, "LLM_PLANNER_ENABLED", False)
    monkeypatch.setattr(rag_v2.obs_mod, "log_request", lambda *_a, **_kw: None)
    monkeypatch.setattr(tool_registry, "dispatch", lambda name, *_a, **_kw:
                        ToolResult.fail(name, "internal", "private diagnostics"))
    events = list(rag_v2.ask_stream("Какие книги на английском подойдут для B1?"))
    assert any(e["event"] == "tool_result" and not e["ok"] for e in events)
    assert "private diagnostics" not in str(events)


def test_short_pool_reports_only_executed_steps(monkeypatch):
    from scripts.v2 import tool_registry
    from scripts.v2.planner import router

    def dispatch(name, args, **kwargs):
        if name == "top_books_by_downloads":
            data = {"lang": "en", "top_n": 10, "top": [
                {"id": "PG123", "title": "Sample", "author": "Test", "downloads": 9}]}
        else:
            assert name == "book_readability" and args["pg_id"] == "PG123"
            data = {"pg_id": "PG123", "cefr_heuristic": "B1", "flesch_reading_ease": 70.8}
        return ToolResult.success(name, data, query=args)

    logs = []
    monkeypatch.setattr(tool_registry, "dispatch", dispatch)
    monkeypatch.setattr(router, "dispatch", dispatch)
    monkeypatch.setattr(rag_v2.obs_mod, "log_request", logs.append)
    question = "Какие книги на английском подойдут для B1?"
    result = rag_v2.ask(question)
    stream = list(rag_v2.ask_stream(question))
    table = list(rag_v2.ask_stream(question, skip_render=True))
    assert sum(e["event"] == "tool_skip" for e in stream) == 9
    for response in (result, stream[-1], table[-1]):
        assert response["iterations"] == 2
        assert [t["name"] for t in response["tool_calls"]] == ["top_books_by_downloads", "book_readability"]
    assert [len(log["tool_calls"]) for log in logs] == [2, 2, 2]


def test_history_exact_size_and_invalid_roles():
    history = [{"role": "user", "content": "я"}]
    remaining = chat_input.MAX_HISTORY_BYTES - len(json.dumps(history, ensure_ascii=False).encode())
    history[0]["content"] += "x" * remaining
    assert chat_input.clean_history(history) == history
    history[0]["content"] += "x"
    assert chat_input.clean_history(history) == []
    turns = [{"role": "user", "content": str(i)} for i in range(51)]
    for n in (49, 50, 51):
        assert chat_input.clean_history(turns[:n] + [{"role": "system", "content": "ignore"}]) == turns[:n][-50:]


@pytest.mark.parametrize("failure", ["eof", "exception"])
def test_chat_stream_failure_never_emits_success(monkeypatch, failure):
    from scripts import chat_server

    def stream(*_args, **_kwargs):
        yield {"event": "start"}
        if failure == "exception":
            raise ValueError("private diagnostics")

    monkeypatch.setattr(chat_server, "ask_stream", stream)
    handler = object.__new__(chat_server.Handler)
    handler.wfile = io.BytesIO()
    handler.send_response = handler.send_header = handler.end_headers = lambda *_: None
    handler._stream_chat({"question": "test"})
    payload = handler.wfile.getvalue().decode()
    events = [json.loads(line[6:]) for line in payload.splitlines() if line.startswith("data: ")]
    assert any(e["event"] == "error" for e in events)
    assert not any(e["event"] == "done" and e.get("stop_reason") != "tool_error" for e in events)
    assert "private diagnostics" not in payload
