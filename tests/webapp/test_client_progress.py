"""Client transports must agree on live progress and partial results."""
import io
import json

import pytest

from scripts import api_loop, chat_server


def _run(monkeypatch, client, events):
    def stream(*args, **kwargs):
        yield from events

    if client == "react":
        monkeypatch.setattr(api_loop.rag_v2, "ask_stream", stream)
        return [e["data"] for e in api_loop.stream_answer("test")]
    monkeypatch.setattr(chat_server, "ask_stream", stream)
    handler = object.__new__(chat_server.Handler)
    handler.wfile = io.BytesIO()
    handler.send_response = handler.send_header = handler.end_headers = lambda *_: None
    handler._stream_chat({"question": "test"})
    return [json.loads(line[6:]) for line in handler.wfile.getvalue().decode().splitlines()
            if line.startswith("data: ")]


@pytest.mark.parametrize("client", ["chat", "react"])
@pytest.mark.parametrize("stop,expected", [
    ({"stop_reason": "max_iterations"}, "max_iterations"),
    ({"stop_reason": "tool_error"}, "tool_error"),
    ({"stop_reason": "unexpected"}, "tool_error"),
    ({"stop_reason": "complete", "partial": True}, "complete"),
])
def test_terminal_status_wins_even_after_success(monkeypatch, client, stop, expected):
    events = [
        {"event": "v4_plan", "steps": [{"tool": "lookup"}], "total": 1,
         "rationale": "private", "render_hint": "private", "_internal": "private"},
        {"event": "tool_call", "name": "lookup", "step_idx": 0,
         "total": 1, "args": {"word": "fog"}},
        {"event": "tool_result", "name": "lookup", "ms": 55, "ok": True},
        {"event": "answer", "text": "ответ"},
        {"event": "done", **stop},
    ]
    out = _run(monkeypatch, client, events)
    assert "private" not in str(out)
    assert out[0]["steps"] == [{"tool": "lookup"}]
    assert out[1]["args"]["word"] == "fog"
    assert (out[1]["step_idx"], out[1]["total"]) == (0, 1)
    assert out[-1]["stop_reason"] == expected and out[-1]["partial"] is True


@pytest.mark.parametrize("client", ["chat", "react"])
@pytest.mark.parametrize("optional,expected", [(False, "tool_error"), (True, "complete")])
def test_failures_do_not_leak_or_go_green(monkeypatch, client, optional, expected):
    events = [
        {"event": "tool_call", "name": "primary", "args": {}},
        {"event": "tool_result", "name": "primary", "ok": True},
        {"event": "tool_call", "name": "extra", "args": {}},
        {"event": "tool_result", "name": "extra", "optional": optional, "ok": False,
         "summary": "private", "exception": "private", "error": "private"},
        {"event": "critic", "status": "unavailable", "summary": "private"},
        {"event": "answer", "text": "ответ"},
        {"event": "done", "tool_calls": [{"name": "extra", "ok": False,
         "error": "private", "result_summary": "private"}]},
    ]
    out = _run(monkeypatch, client, events)
    assert "private" not in str(out)
    assert out[-1]["stop_reason"] == expected and out[-1]["partial"] is True


@pytest.mark.parametrize("client", ["chat", "react"])
def test_abandoned_tool_cannot_complete(monkeypatch, client):
    out = _run(monkeypatch, client, [
        {"event": "tool_call", "name": "lost"},
        {"event": "answer", "text": "partial"},
        {"event": "done", "stop_reason": "complete"},
    ])
    assert out[-1]["stop_reason"] == "tool_error" and out[-1]["partial"] is True


@pytest.mark.parametrize("question", ["\ud800", {"private": "do not echo"}])
def test_invalid_input_is_not_echoed(question):
    pytest.importorskip("fastapi")
    pytest.importorskip("openpyxl")
    from fastapi.testclient import TestClient
    from api.main import app

    resp = TestClient(app).post("/api/query", content=json.dumps({"question": question}),
                                headers={"content-type": "application/json"})
    assert resp.status_code == 422
    assert "private" not in resp.text and "do not echo" not in resp.text
