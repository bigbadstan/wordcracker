"""Old style comparisons are enriched at read time, within one session only."""

import time

import pytest

from scripts import accounts
from scripts.v2.planner import research


QUESTION = "Кто похож на Дойла?"
SCOPE = {"intent": "author_closest", "author_label": "doyle",
         "author_name": "Doyle, Arthur Conan"}


def _item(key, question=QUESTION, **extra):
    return {"id": key, "parent_id": None, "kind": "scope", "intent": "author_closest",
            "action": "query", "words": [], "scope": {}, "question": question,
            "answer_md": "Other names: Wilde and Wells",
            "tables": [{"tool": "author_influences.top", "columns": ["author"],
                        "rows": [["Wilde, Oscar"]]}], **extra}


def _state(*items):
    return {"items": list(items), "activeId": items[0]["id"], "selected": [], "collections": []}


def test_bootstrap_reads_only_signed_in_owners_original_question(tmp_path, monkeypatch):
    origin = "https://research.example"
    monkeypatch.setenv("WC_GOOGLE_CLIENT_ID", "123-test.apps.googleusercontent.com")
    monkeypatch.setenv("WC_PUBLIC_ORIGIN", origin)
    monkeypatch.setenv("WC_ACCOUNT_DB", str(tmp_path / "private.sqlite"))
    token = "x" * 43
    state = _state(_item("one"), _item("two", "unrelated", intent="author_vocab"))
    raw = accounts._encoded(state)
    with accounts._database() as db:
        db.execute("INSERT INTO sessions VALUES(?,?,?,?,?)",
                   (accounts._proof_digest(token), "owner", "csrf", "Member", int(time.time()) + 300))
        db.execute("INSERT INTO members VALUES('owner',7,?)", (raw,))
        db.execute("INSERT INTO members VALUES('other',3,?)",
                   (accounts._encoded(_state(_item("one", "other account"))),))

    calls = []
    monkeypatch.setattr(research, "recover_style_scope", lambda q: calls.append(q) or SCOPE)
    headers = {"cookie": f"{accounts.SESSION}={token}", "origin": origin,
               "x-wc-client": "1", "content-type": "application/json"}
    state["items"][0]["scope"] = SCOPE
    for _ in range(2):
        status, data, cookies = accounts.handle("bootstrap", headers, b"{}")
        assert status == 200 and not cookies
        assert data["revision"] == 7 and data["state"] == state
    assert calls == [QUESTION, QUESTION]  # no cache across requests
    with accounts._database() as db:
        row = db.execute("SELECT revision,notebook FROM members WHERE subject='owner'").fetchone()
        assert tuple(row) == (7, raw)


def test_only_empty_style_queries_are_eligible_and_failures_are_isolated(monkeypatch):
    calls = []

    def recover(question):
        calls.append(question)
        if question == "unavailable":
            raise RuntimeError("optional data unavailable")
        if question == "untrusted":
            return {**SCOPE, "author_regex": ".*"}
        return SCOPE if question == QUESTION else {}

    monkeypatch.setattr(research, "recover_style_scope", recover)
    old = _item("a")
    del old["scope"]
    state = _state(old, _item("b"), _item("c", "ambiguous"), _item("d", "ambiguous"),
                   _item("e", "unavailable"), _item("f", "untrusted"),
                   _item("g", "already resolved", scope=SCOPE),
                   _item("h", "different", intent="author_influences"),
                   _item("i", "modified", action="edit"), _item("j", "x" * 513),
                   _item("k", "words", kind="words", words=["sea"]), _item("l", "   "))
    restored = accounts._restored_notebook(accounts._encoded(state))
    assert sorted(calls) == sorted([QUESTION, "ambiguous", "unavailable", "untrusted"])
    state["items"][0]["scope"] = state["items"][1]["scope"] = SCOPE
    assert restored == state


def test_active_result_first_and_distinct_question_work_bounded(monkeypatch):
    calls = []
    monkeypatch.setattr(research, "recover_style_scope", lambda q: calls.append(q) or SCOPE)
    state = _state(*(_item(str(n), f"question {n}") for n in range(150)))
    restored = accounts._restored_notebook(accounts._encoded(state))
    assert len(calls) == accounts._STYLE_RECOVERY_LIMIT
    assert calls[:2] == ["question 0", "question 149"]
    assert restored["items"][0]["scope"] == restored["items"][-1]["scope"] == SCOPE
    assert restored["items"][1]["scope"] == {}


@pytest.mark.parametrize("spare", [0, -1])
def test_size_limit_includes_the_next_save_envelope(monkeypatch, spare):
    monkeypatch.setattr(research, "recover_style_scope", lambda q: SCOPE)
    state = _state(_item("a"), _item("b"))
    size = len(accounts._encoded(state).encode())
    growth = len(accounts._encoded(SCOPE).encode()) - 2
    state["items"][0]["answer_md"] += "x" * (accounts.MAX_STATE - 64 - size - growth - spare)
    restored = accounts._restored_notebook(accounts._encoded(state))
    if spare == 0:
        state["items"][0]["scope"] = SCOPE
    assert restored == state
    assert len(accounts._encoded(restored).encode()) <= accounts.MAX_STATE - 64
