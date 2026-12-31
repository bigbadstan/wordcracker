"""Legacy author scopes are restored in one bootstrap response only."""

import time
from unittest.mock import Mock

import pytest

from scripts import accounts
from scripts.v2.planner import research


QUESTION = "Кто похож на Дойла?"
SCOPE = {"intent": "author_closest", "author_label": "doyle",
         "author_name": "Doyle, Arthur Conan"}
PAIR_QUESTION = "Сравни По и Лавкрафта"
PAIR = {"intent": "author_compare", "authors": ["Poe, Edgar Allan", "Lovecraft, H. P. (Howard Phillips)"]}


def _item(key, question=QUESTION, **extra):
    return {"id": key, "parent_id": None, "kind": "scope", "intent": "author_closest",
            "action": "query", "words": [], "scope": {}, "question": question,
            "answer_md": "Other names: Wilde and Wells",
            "tables": [{"tool": "author_influences.top", "columns": ["author"],
                        "rows": [["Wilde, Oscar"]]}], **extra}


def _state(*items):
    return {"items": list(items), "activeId": items[0]["id"], "selected": [], "collections": []}


@pytest.mark.parametrize("question,scope,resolver", [
    (QUESTION, SCOPE, "recover_style_scope"),
    (PAIR_QUESTION, PAIR, "recover_comparison_scope"),
])
def test_bootstrap_reads_only_signed_in_owners_original_question(tmp_path, monkeypatch, question, scope, resolver):
    origin = "https://research.example"
    monkeypatch.setenv("WC_GOOGLE_CLIENT_ID", "123-test.apps.googleusercontent.com")
    monkeypatch.setenv("WC_PUBLIC_ORIGIN", origin)
    monkeypatch.setenv("WC_ACCOUNT_DB", str(tmp_path / "private.sqlite"))
    token = "x" * 43
    state = _state(_item("one", question, intent=scope["intent"]), _item("two", "unrelated", intent="author_vocab"))
    raw = accounts._encoded(state)
    with accounts._database() as db:
        db.execute("INSERT INTO sessions VALUES(?,?,?,?,?)",
                   (accounts._proof_digest(token), "owner", "csrf", "Member", int(time.time()) + 300))
        db.execute("INSERT INTO members VALUES('owner',7,?)", (raw,))
        db.execute("INSERT INTO members VALUES('other',3,?)",
                   (accounts._encoded(_state(_item("one", "other account", intent=scope["intent"]))),))

    calls = []
    monkeypatch.setattr(research, resolver, lambda q: calls.append(q) or scope)
    headers = {"cookie": f"{accounts.SESSION}={token}", "origin": origin,
               "x-wc-client": "1", "content-type": "application/json"}
    state["items"][0]["scope"] = scope
    for _ in range(2):
        status, data, cookies = accounts.handle("bootstrap", headers, b"{}")
        assert status == 200 and not cookies
        assert data["revision"] == 7 and data["state"] == state
    assert calls == [question, question]  # no cache across requests
    with accounts._database() as db:
        row = db.execute("SELECT revision,notebook FROM members WHERE subject='owner'").fetchone()
        assert tuple(row) == (7, raw)


def test_old_comparison_reaches_reading_followup_and_validates_on_next_save(monkeypatch):
    from scripts.v2.entity_resolver_v6 import prominence

    index = {"by_canonical": dict.fromkeys(PAIR["authors"], {})}
    monkeypatch.setattr(prominence, "get_prominence_index", lambda: index)
    card = _item("poets", PAIR_QUESTION, intent="author_compare")
    restored = accounts._restored_notebook(accounts._encoded(_state(card)))
    saved = restored["items"][0]
    assert saved == {**card, "scope": PAIR}
    research._read_scope(saved["scope"])
    source = {key: saved[key] for key in ("id", "scope", "words")}
    turn = research.Turn.read({"version": 1, "source": source})
    plan = turn.resolve("а кого легче читать? и покажи пару книг с уровнем чтения")
    assert plan.intent == "book_readability_compare" and plan.entities.top_n == 1
    assert plan.entities.raw_misc["author_pair"] == PAIR["authors"]
    # Exercise all save validations without committing a database change.
    db = Mock()
    db.execute.return_value.rowcount = 1
    assert accounts._save(db, "owner", {"state": restored, "revision": 7}) == {"revision": 8}
    assert db.execute.call_args.args[1] == (accounts._encoded(restored), "owner", 7)


def test_mixed_recovery_has_one_budget_and_distinct_keys_per_intent(monkeypatch):
    calls = []
    monkeypatch.setattr(research, "recover_style_scope", lambda q: calls.append(("one", q)) or SCOPE)
    monkeypatch.setattr(research, "recover_comparison_scope", lambda q: calls.append(("pair", q)) or PAIR)
    state = _state(_item("active", "same", intent="author_compare"),
                   _item("duplicate", "same", intent="author_compare"),
                   *(_item(str(i), str(i)) for i in range(20)), _item("last", "same"))
    restored = accounts._restored_notebook(accounts._encoded(state))
    assert calls == [("pair", "same"), ("one", "same"), *(("one", str(i)) for i in range(19, 9, -1))]
    cards = restored["items"]
    assert cards[0]["scope"] == cards[1]["scope"] == PAIR
    assert cards[-1]["scope"] == SCOPE and cards[2]["scope"] == {}


def test_comparison_recovery_skips_edits_resolved_cards_and_invalid_pairs(monkeypatch):
    responses = {"style": SCOPE, "one": {"intent": "author_compare", "authors": ["Single"]},
                 "unsafe": dict(PAIR, author_regex=".*"), "bad": dict(PAIR, top_n=-1),
                 "duplicate": dict(PAIR, authors=["Same", "same"]), "valid": PAIR}
    calls = []

    def recover(q):
        calls.append(q)
        return responses[q]

    monkeypatch.setattr(research, "recover_comparison_scope", recover)

    def item(key, **extra):
        return _item(key, key, intent="author_compare", **extra)

    state = _state(*(item(k) for k in responses), item("edit", action="edit"),
                   item("resolved", scope=PAIR), item("words", kind="words", words=["sea"]))
    restored = accounts._restored_notebook(accounts._encoded(state))
    assert sorted(calls) == sorted(responses)
    state["items"][len(responses) - 1]["scope"] = PAIR
    assert restored == state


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


@pytest.mark.parametrize("scope,resolver", [(SCOPE, "recover_style_scope"), (PAIR, "recover_comparison_scope")])
@pytest.mark.parametrize("spare", [0, -1])
def test_size_limit_includes_the_next_save_envelope(monkeypatch, spare, scope, resolver):
    monkeypatch.setattr(research, resolver, lambda q: scope)
    state = _state(_item("a", intent=scope["intent"]), _item("b", intent=scope["intent"]))
    size = len(accounts._encoded(state).encode())
    growth = len(accounts._encoded(scope).encode()) - 2
    state["items"][0]["answer_md"] += "x" * (accounts.MAX_STATE - 64 - size - growth - spare)
    restored = accounts._restored_notebook(accounts._encoded(state))
    if spare == 0:
        state["items"][0]["scope"] = scope
    assert restored == state
    assert len(accounts._encoded(restored).encode()) <= accounts.MAX_STATE - 64
