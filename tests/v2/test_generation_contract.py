"""Protocol regressions, replayed without network or a local GPU."""
import json
import threading
from unittest.mock import Mock

import pytest

from scripts.v2 import rag_v2
from scripts.v2.planner.plan import QueryPlan
from scripts.v2.planner.entities import Entities


def render(monkeypatch, frames, on_delta=None):
    response = Mock()
    response.iter_lines.return_value = [
        frame if isinstance(frame, bytes) else json.dumps(frame).encode()
        for frame in frames
    ]
    post = Mock(return_value=response)
    monkeypatch.setattr(rag_v2.requests, "post", post)
    plan = QueryPlan(intent="word_contexts", entities=Entities(), steps=[])
    try:
        result = rag_v2._llm_render(
            "Where is it used?", plan, [], model="wordcracker:v2",
            ollama_host="http://unused", on_delta=on_delta,
            cancel_event=threading.Event(),
        )
    finally:
        response.close.assert_called()
    return result, post.call_args.kwargs["json"]


def chunk(text, **kw):
    return dict(message={"content": text}, **kw)


@pytest.mark.parametrize("frames", [
    [], [b"{bad"], [b"null"], [chunk("broken", done=False)],
    [chunk("broken"), {"error": "internal info"}],
    [chunk("broken"), b"invalid", {"done": True}],
    [chunk("cut", done=True, done_reason="length")],
    [chunk("cut", done=True, finish_reason="length")],
    [chunk("", done=True, truncated=True)],
    [chunk("<think>not finished", done=True)],
    [{"message": {"thinking": "x", "content": None}, "done": True}],
    [{"message": {"content": ["not a string"]}, "done": True}],
])
def test_failed_stream_is_never_a_valid_answer(monkeypatch, frames):
    with pytest.raises(rag_v2.RenderStreamError):
        render(monkeypatch, frames)


def test_only_final_answer_reaches_deltas(monkeypatch):
    deltas = []
    frames = [
        {"message": {"reasoning_content": "unused"}, "done": False},
        chunk("<thi"), chunk("nk>draft"), chunk("</thi"),
        chunk("nk>"), chunk("Ответ"), chunk(" на вопрос"),
        {"done": True, "done_reason": "stop", "eval_count": 70},
    ]
    (answer, meta), payload = render(monkeypatch, frames, deltas.append)
    assert "".join(deltas).strip() == answer == "Ответ на вопрос"
    assert meta["eval_tokens"] == 70
    assert payload["options"]["num_predict"] >= 1024
    assert payload["options"]["num_predict"] < payload["options"]["num_ctx"]
    assert meta["budget_input"] < payload["options"]["num_ctx"] - 3000


def test_deterministic_intro_no_external_review(monkeypatch):
    monkeypatch.setattr(rag_v2.requests, "post", Mock(side_effect=AssertionError))
    monkeypatch.setattr(rag_v2.obs_mod, "log_request", lambda *a: None)
    q = "Что ты умеешь?"
    result = rag_v2.ask(q)
    events = list(rag_v2.ask_stream(q))
    assert result["answer"] == rag_v2._intro_text()
    assert result["critic"]["verified"] is None
    assert result["critic"]["status"] == "skipped"
    assert events[-1]["event"] == "done"
    assert events[-2]["text"] == result["answer"]
    assert events[-3]["verified"] is None
    rag_v2.requests.post.assert_not_called()



def test_shared_history_limit_is_utf8_bytes():
    from scripts.chat_input import clean_history, MAX_HISTORY_BYTES, MAX_HISTORY_TURNS
    history = [{"role": "user", "content": "я" * 2000} for _ in range(60)]
    history[-1]["content"] = "last"
    clipped = clean_history(history)
    assert clipped[-1]["content"] == "last"
    assert 1 < len(clipped) < MAX_HISTORY_TURNS
    assert len(json.dumps(clipped, ensure_ascii=False).encode()) <= MAX_HISTORY_BYTES
    assert len(clean_history([history[-1]] * 65)) == MAX_HISTORY_TURNS
