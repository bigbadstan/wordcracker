"""Synthetic deadlines and live progress. No real network, alarm or sleep."""
import threading
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from scripts.v2 import budget, rag_v2 as rag, tool_registry as tools
from scripts.v2._types import ToolResult
from scripts.v2.planner import history, llm_intent, llm_planner, router
from scripts.v2.planner.entities import Entities
from scripts.v2.planner.plan import PlanStep, QueryPlan
from scripts.v2.planner.plan_spec import PlanSpec, PlanStepSpec


def _spec():
    return PlanSpec(intent_hint="word_contexts", steps=[
        PlanStepSpec(id="s2", tool="lookup", args={"word": "$s1.word"}, needs=["s1"]),
        PlanStepSpec(id="s1", tool="source", args={}),
    ])


def _linear():
    return QueryPlan("word_contexts", Entities(), [PlanStep("source", {})])


@pytest.fixture
def scenario(monkeypatch):
    calls = []
    def dispatch(tool, args, **kwargs):
        calls.append((tool, args))
        return ToolResult.success(tool, {"word": "shore"}, query=args)
    report = SimpleNamespace(plan=_spec(), ok=True, clarify=None, elapsed_s=0, attempts=1)
    monkeypatch.setattr(llm_planner, "LLM_PLANNER_ENABLED", True)
    monkeypatch.setattr(llm_planner, "plan_query", lambda *a, **kw: report)
    monkeypatch.setattr(llm_intent, "classify_and_extract", lambda *a, **kw: None)
    monkeypatch.setattr(router, "dispatch", dispatch)
    monkeypatch.setattr(tools, "dispatch", dispatch)
    monkeypatch.setattr(rag.obs_mod, "log_request", lambda *a: None)
    monkeypatch.setattr(rag, "_llm_render", Mock(return_value=("generated", {})))
    monkeypatch.setattr(rag.critic_mod, "review", Mock(return_value=rag.critic_mod.CriticVerdict(
        verified=True, summary="ok", unsupported_claims=[], missing_caveats=[])))
    return calls


@pytest.mark.parametrize("query,prior", [
    ("zzzz?", []), ("возьми их", [{"role": "user", "content": "топ слов Дойла"}]),
])
def test_stream_yields_before_dispatch_and_cancel_stops_siblings(scenario, query, prior):
    cancel = threading.Event()
    stream = rag.ask_stream(query, history=prior, cancel_event=cancel, skip_render=True)
    plan = next(ev for ev in stream if ev["event"] == "v4_plan")
    assert not scenario
    assert [s["id"] for s in plan["steps"]] == ["s1", "s2"]
    assert next(stream)["event"] == "tool_call" and not scenario
    assert next(stream)["event"] == "tool_result" and scenario == [("source", {})]
    call = next(stream)
    assert (call["name"], call["args"], call["step_idx"], call["total"]) == (
        "lookup", {"word": "shore"}, 1, 2)
    cancel.set()
    assert list(stream) == [] and len(scenario) == 1


@pytest.mark.parametrize("make", [_linear, _spec])
@pytest.mark.parametrize("before", [True, False])
def test_request_clock_includes_planning_and_last_call(make, before):
    b = budget.RequestBudget(wall_clock_s=10)
    if before:
        b.ts_start -= 20
    def slow(name, args, **kw):
        b.ts_start -= 20
        return ToolResult.success(name, {"word": "shore"})
    with patch.object(router, "dispatch", side_effect=slow) as call:
        result = router.execute(make(), budget=b)
    assert result.budget_exceeded and call.call_count == int(not before)
    assert [e.kind for e in result.events].count("budget_exceeded") == 1


@pytest.mark.parametrize("mode", ["sync", "sse", "data"])
def test_expired_request_never_runs_tools_model_or_positive_review(scenario, mode, monkeypatch):
    envelope = rag._v5_pipeline_envelope("test")
    envelope["t0"] -= 100
    monkeypatch.setattr(rag, "_v5_pipeline_envelope", lambda *a, **k: envelope)
    classify = Mock(return_value=None)
    planner = Mock(return_value=None)
    monkeypatch.setattr(llm_intent, "classify_and_extract", classify)
    monkeypatch.setattr(llm_planner, "plan_query", planner)
    if mode == "sync":
        out = rag.ask("zzzz?")
        assert out["critic"]["verified"] is None
    else:
        events = list(rag.ask_stream("zzzz?", skip_render=mode == "data"))
        out = events[-1]
        assert sum(e["event"] == "budget_exceeded" for e in events) == 1
        assert not any(e.get("verified") for e in events)
    assert out["stop_reason"] == "max_iterations"
    assert not scenario and not rag._llm_render.called and not rag.critic_mod.review.called
    classify.assert_not_called()
    planner.assert_not_called()


def test_cancellation_inside_scan_is_local_and_uncached():
    cancel = threading.Event()
    b = budget.RequestBudget()
    b.cancel_event = cancel
    def scan():
        cancel.set()
        budget.check_deadline()
        return ToolResult.success("scan", {"words": ["partial"]})
    spec = tools.ToolSpec(name="scan", category="statistics", description="", input_schema={},
                          cacheable=True, fn=scan)
    with patch.dict(tools.REGISTRY, {"scan": spec}), \
            patch("scripts.v2.cache.cache_get", return_value=None), \
            patch("scripts.v2.cache.cache_put") as put:
        r = tools.dispatch("scan", {})
        assert r.ok
        cancel.clear()
        put.reset_mock()
        r = tools.dispatch("scan", {}, budget=b)
        assert not r.ok and r.error.type == "timeout"
        put.assert_not_called()
    budget.check_deadline()


@pytest.mark.parametrize("name", ["word_freq_timeline", "word_freq_timelines"])
def test_local_scan_publishes_progress_and_gets_remaining_solo_budget(name, monkeypatch):
    calls = []
    plan = QueryPlan("word_timeline", Entities(), [PlanStep(name, {})])
    monkeypatch.setattr(history, "local_followup_plan", lambda q, h: plan)
    monkeypatch.setattr(rag.obs_mod, "log_request", lambda *a: None)
    envelope = rag._v5_pipeline_envelope("test")
    envelope["t0"] -= 5
    monkeypatch.setattr(rag, "_v5_pipeline_envelope", lambda *a, **k: envelope)

    def scan():
        calls.append(name)
        budget.check_deadline()
        return ToolResult.success(name, {"word": "shore"})

    spec = tools.ToolSpec(name=name, category="statistics", description="", input_schema={},
                          cacheable=False, fn=scan)
    with patch.dict(tools.REGISTRY, {name: spec}), patch.object(tools, "_signal_timeout") as alarm:
        stream = rag.ask_stream("возьми их", skip_render=True)
        assert next(ev for ev in stream if ev["event"] == "tool_call")["name"] == name
        assert not calls
        assert next(stream)["event"] == "tool_result" and calls == [name]
        assert 80 <= alarm.call_args.args[0] <= 85
        assert list(stream)[-1]["stop_reason"] == "complete"


@pytest.mark.parametrize("stream", [True, False])
def test_expiry_after_one_result_skips_siblings_and_preserves_evidence(scenario, monkeypatch, stream):
    def late(name, args, *, budget):
        scenario.append(name)
        budget.ts_start -= 100
        return ToolResult.success(name, {"matches": [{"snippet": "available"}]})

    monkeypatch.setattr(router, "dispatch", late)
    if stream:
        events = list(rag.ask_stream("zzzz?", stream_render=True))
        out = events[-1]
        assert not any(e.get("verified") for e in events)
        assert sum(e["event"] == "budget_exceeded" for e in events) == 1
    else:
        out = rag.ask("zzzz?")
        assert out["critic"]["verified"] is None
    assert out["partial"] and out["stop_reason"] == "max_iterations"
    assert out["iterations"] == 1 and scenario == ["source"]
    assert not rag._llm_render.called and not rag.critic_mod.review.called


def test_local_clarification_bypasses_planners_without_history(monkeypatch):
    plan = QueryPlan("clarify", Entities(), [], needs_clarify=True, clarify_question="choose")
    monkeypatch.setattr(history, "local_followup_plan", lambda q, h: plan)
    monkeypatch.setattr(rag.obs_mod, "log_request", lambda *a: None)
    with patch.object(llm_planner, "plan_query") as planner, \
            patch.object(llm_intent, "classify_and_extract") as classify:
        assert rag.ask("zzzz?")["answer"] == "choose"
        assert next(e["text"] for e in rag.ask_stream("zzzz?") if e["event"] == "answer") == "choose"
        classify.assert_not_called()
        planner.assert_not_called()


def test_close_joins_live_render_worker(scenario, monkeypatch):
    cancel = threading.Event()
    workers = []

    def rendering(*args, on_delta, cancel_event, **kwargs):
        workers.append(threading.current_thread())
        on_delta("draft\n")
        assert cancel_event.wait(timeout=2)
        raise rag.RenderCancelled("disconnected")

    monkeypatch.setattr(rag, "_dispatch_render", rendering)
    stream = rag.ask_stream("zzzz?", cancel_event=cancel, stream_render=True)
    assert next(e["delta"] for e in stream if e["event"] == "render_token") == "draft\n"
    stream.close()
    assert cancel.is_set() and not workers[0].is_alive()
    rag.critic_mod.review.assert_not_called()


def test_legacy_scan_uses_same_remaining_budget_and_rejects_late_result(monkeypatch):
    name = "word_freq_timeline"
    b = budget.RequestBudget.for_intent("word_timeline", single_tool=name)
    b.ts_start -= 5

    def expired():
        b.ts_start -= 100
        return {"rows": [1]}

    monkeypatch.delitem(tools.REGISTRY, name, raising=False)
    monkeypatch.setattr(tools, "_load_legacy_dispatch", lambda: {name: expired})
    with patch.object(tools, "_signal_timeout") as alarm:
        result = tools.dispatch(name, {}, budget=b)
    assert 80 <= alarm.call_args.args[0] <= 85
    assert not result.ok and result.error.type == "timeout"


def test_cancel_after_start_skips_planning(scenario):
    cancel = threading.Event()
    stream = rag.ask_stream("zzzz?", cancel_event=cancel)
    assert next(stream)["event"] == "start"
    cancel.set()
    with patch.object(llm_planner, "plan_query") as planner:
        assert not list(stream)
        planner.assert_not_called()
    assert not scenario


def _timeline_spec(n=2):
    return PlanSpec(intent_hint="word_timeline", steps=[
        PlanStepSpec(id=f"s{i}", tool="word_freq_timeline",
                     args={"word": "shore" if i == 0 else "sea", "bucket_years": 10})
        for i in range(n)])


@pytest.mark.parametrize("n", [2, 12, 50])
def test_equivalent_timelines_share_one_scan_without_mutating_plan(n, scenario):
    spec = _timeline_spec(n)
    spec.steps[0].args["basis"] = "auto"
    result = router.execute(spec)
    assert scenario == [("word_freq_timelines", {
        "words": ["shore"] + ["sea"] * (n - 1), "bucket_years": 10, "basis": "auto",
    })]
    assert len(spec.steps) == n and spec.steps[0].args["word"] == "shore"
    assert len(result.plan.steps) == len(result.results) == 1


@pytest.mark.parametrize("change", [
    {"args": {"word": "$s0.word", "bucket_years": 10}},
    {"needs": ["s0"]}, {"tool": "other"}, {"optional": True},
    {"args": {"word": "sea", "bucket_years": 5}},
    {"args": {"word": "sea", "bucket_years": 10, "language": "fr"}},
    {"args": {"word": "sea waves", "bucket_years": 10}},
])
def test_bound_or_mismatched_timeline_steps_stay_separate(change):
    spec = _timeline_spec()
    for field, value in change.items():
        setattr(spec.steps[1], field, value)
    assert router.coalesce_timelines(spec) is spec


@pytest.mark.parametrize("basis", ["pub_year", "birth_plus_30"])
def test_distinct_legacy_date_policies_do_not_get_combined(basis):
    spec = _timeline_spec()
    for step in spec.steps:
        step.args["basis"] = basis
    assert router.coalesce_timelines(spec) is spec


def test_v4_scan_plan_progress_and_dispatch_agree(scenario, monkeypatch):
    spec = _timeline_spec()
    report = SimpleNamespace(plan=spec, ok=True, clarify=None, elapsed_s=0, attempts=1)
    monkeypatch.setattr(llm_planner, "plan_query", lambda *a, **kw: report)
    stream = rag.ask_stream("zzzz?", skip_render=True)
    plan = next(e for e in stream if e["event"] == "v4_plan")
    assert plan["total"] == 1 and not scenario
    assert next(stream)["name"] == "word_freq_timelines"
    assert list(stream)[-1]["iterations"] == 1
    assert len(spec.steps) == 2 and len(scenario) == 1


def test_unverifiable_timelines_do_not_become_current_usage_claims(scenario):
    plan = QueryPlan("word_timeline", Entities(),
                     [PlanStep("word_freq_timelines", {"words": ["sea", "shore"]})])
    result = ToolResult.success("word_freq_timelines", {"timelines": [{"word": "sea"}]})
    answer, _ = rag._dispatch_render("Modern usage?", plan, [result], model="stub", ollama_host="")
    assert answer and not rag._llm_render.called


def test_catalog_distinguishes_current_usage_from_historical_counts():
    from scripts.v2.planner.tool_catalog import build_planner_prompt

    prompt = build_planner_prompt()
    assert "ONE word_freq_timelines" in prompt
    assert "word_usage_reference only as a heuristic" in prompt
