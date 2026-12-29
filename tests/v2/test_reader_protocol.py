"""Reader preferences are user filters. They never become stored answer data."""
from copy import deepcopy
from dataclasses import replace
import json

import pytest
from scripts.v2.planner.research import Turn, validate, validate_reader_settings

BASE = dict(cefr="B2", author_label="doyle", author_name="Doyle, Arthur Conan",
            known=["bright"], focus=["fog", "mist"], read=["PG244", "PG1661"])


def operation(**changes):
    return dict(version=1, source=None, action="reader", params={**deepcopy(BASE), **changes})


@pytest.mark.parametrize("patch", [
    {"cefr": "A3"}, {"cefr": None}, {"focus": "mist"}, {"focus": ["one"] * 31},
    {"known": ["mist"]}, {"read": ["PG1", "PG1"]}, {"read": ["U1"]},
    {"read": [f"PG{i + 1}" for i in range(101)]}, {"read": ["pg12.txt"]},
    {"author_regex": "^.*"}, {"author_label": "wilde"}, {"author_name": "Doyle, .*"},
    {"author_name": "Thorne, Guy"}, {"known": ["Bright"]}, {"focus": ["<b>"]},
    {"known": ["o'clock"], "focus": ["o’clock"]},
    {"known": [None]}, {"read": [[]]}, {"steps": []}, {"answer": "guessed"},
])
def test_untrusted_inputs(patch):
    with pytest.raises(ValueError):
        validate(operation(**patch))


@pytest.mark.parametrize("field", ["cefr", "known", "focus", "read"])
def test_missing_inputs(field):
    r = operation()
    del r["params"][field]
    with pytest.raises(ValueError):
        Turn.read(r)


def test_no_source_no_history_and_no_self_training():
    ctx = operation()
    turn = Turn.read(ctx)
    plan = turn.resolve("Подбери книги по моему профилю")
    assert plan.intent == "learning_books" and len(plan.steps) == 11
    assert plan.steps[0].args["author_regex"] == "^Doyle, Arthur Conan"
    assert set(plan.steps[0].args["exclude_pg_ids"]) == set(BASE["read"])
    assert "bright" not in str(plan.steps) and "mist" not in str(plan.steps)
    result = turn.finish(plan, [], False)["result"]
    assert result["action"] == "reader" and result["parent_id"] is None
    assert result["scope"]["cefr"] == "B2" and result["scope"]["author_name"] == BASE["author_name"]
    source = {k: result[k] for k in ("id", "scope", "words")}
    changed = dict(operation(cefr="B1"), source=source)
    again = Turn.read(changed)
    other = again.resolve("Теперь B1")
    assert again.finish(other, [], False)["result"]["parent_id"] == result["id"]
    assert other.entities.cefr == "B1"
    assert ctx == operation() and "bright" not in json.dumps(result)
    assert Turn.read(dict(version=1, source=source)).resolve("А теперь B1?").entities.raw_misc.get("reader") is None


@pytest.mark.parametrize("reason", ["level", "disabled"])
def test_missing_reader_config_is_a_clarification(reason):
    t = Turn.read(dict(version=1, source=None, action="reader", params=dict(reason=reason)))
    plan = t.resolve("Что почитать по профилю?")
    assert plan.needs_clarify and "профил" in plan.clarify_question.lower() and not plan.steps


def test_settings_are_bounded_without_interests_or_history():
    r = dict(enabled=True, level="", known=["anæmic"], read=["PG111"])
    validate_reader_settings(r)
    for invalid in [dict(known=["wind"]*201), dict(enabled=1), dict(level="B3"), dict(authors=[]),
                    dict(level=None), dict(read=["PG0"]), dict(known=["bad word"])]:
        with pytest.raises(ValueError):
            validate_reader_settings({**r, **invalid})


def test_exclusions_not_public():
    from scripts.v2.rag_v2 import _visible_args
    private = dict(exclude_pg_ids=["PG1"], lang="en")
    assert _visible_args(private) == dict(lang="en")
    assert "exclude_pg_ids" in private


def test_private_exclusion_list_bypasses_shared_tool_cache(monkeypatch):
    from scripts.v2 import cache, tool_registry as registry
    from scripts.v2.tool_registry import ToolResult
    seen = []
    monkeypatch.setattr(cache, "cache_get", lambda *a, **k: seen.append("read"))
    monkeypatch.setattr(cache, "cache_put", lambda *a, **k: seen.append("write"))
    spec = registry.REGISTRY["top_books_by_downloads"]
    monkeypatch.setitem(registry.REGISTRY, "top_books_by_downloads", replace(
        spec, fn=lambda **k: ToolResult.success(tool=spec.name, data={"top": []})))
    assert registry.dispatch(spec.name, {"for_reading": True, "exclude_pg_ids": ["PG244"]}).ok
    assert seen == []
    assert registry.dispatch(spec.name, {"for_reading": True}).ok
    assert seen == ["read", "write"]
