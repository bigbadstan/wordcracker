"""The slow cold corpus scans need a bounded window, even after planning."""
import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from scripts.v2 import rag_v2, tool_registry as tr
from scripts.v2._types import ToolResult
from scripts.v2.budget import RequestBudget


@pytest.mark.parametrize("intent,name", [
    ("word_timeline", "word_freq_timeline"),
    ("period_vocab", "top_ngrams_by_author"),
])
def test_single_scan_can_finish_inside_existing_request_ceiling(intent, name):
    start = time.perf_counter() - 4
    envelope = {"t0": start}
    budget = rag_v2._v5_budget_from_envelope(
        envelope, intent_label=intent, steps=[SimpleNamespace(tool=name)])
    assert budget.ts_start == start
    assert budget.wall_clock_s == 90
    assert envelope["budget"] is budget
    spec = tr.ToolSpec(name=name, category="statistics", description="stub", input_schema={}, cacheable=False,
                       fn=lambda: ToolResult.success(tool=name, data={}))
    with patch.dict(tr.REGISTRY, {name: spec}), patch.object(tr, "_signal_timeout") as limit:
        assert tr.dispatch(name, {}, budget=budget).ok
        assert 80 <= limit.call_args.args[0] <= 86
        spec.timeout_s = 8
        assert tr.dispatch(name, {}, budget=budget).ok
        assert limit.call_args.args[0] == 8


@pytest.mark.parametrize("intent,tools", [
    ("word_timeline", ["word_freq_timeline", "word_freq_timeline"]),
    ("period_vocab", ["other"]),
    ("other", ["top_ngrams_by_author"]),
    ("word_timeline", []),
])
def test_other_plans_keep_their_existing_budget(intent, tools):
    budget = rag_v2._v5_budget_from_envelope(
        {"t0": time.perf_counter()}, intent_label=intent,
        steps=[SimpleNamespace(tool=t) for t in tools])
    assert budget.wall_clock_s == RequestBudget.for_intent(intent).wall_clock_s
    assert budget.wall_clock_s <= 60
    assert budget.scan_tool is None
