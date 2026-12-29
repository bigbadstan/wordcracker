"""Account contract through both HTTP adapters, without sockets or a live IdP.

All session, CSRF, nonce, expiry, SQLite and document checks run as in production.
Only the external Google token verifier is replaced with synthetic claims.
"""
from __future__ import annotations

import io
import json
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import pytest

from scripts import accounts


ORIGIN = "https://research.example"
CLIENT_ID = "123-synthetic.apps.googleusercontent.com"
HEADERS = {"Origin": ORIGIN, "X-WC-Client": "1"}
ACCOUNT = "/api/account/"
PROTECTED = {
    "standalone": ("/api/chat", "/api/chat/stream", "/api/flag_bad_answer"),
    "api": ("/api/query", "/api/export/xlsx"),
}


def _standalone(request):
    """Drive BaseHTTPRequestHandler's real parser and both Set-Cookie headers."""
    import httpx
    from scripts.chat_server import Handler

    handler = object.__new__(Handler)
    line = request.method.encode() + b" " + request.url.raw_path + b" HTTP/1.0\r\n"
    headers = b"".join(k + b": " + v + b"\r\n" for k, v in request.headers.raw)
    handler.rfile = io.BytesIO(line + headers + b"\r\n" + request.content)
    handler.wfile = io.BytesIO()
    handler.handle_one_request()
    head, body = handler.wfile.getvalue().split(b"\r\n\r\n", 1)
    status, *fields = head.split(b"\r\n")
    return httpx.Response(int(status.split()[1]), content=body,
                          headers=[line.split(b": ", 1) for line in fields])


@pytest.fixture(params=list(PROTECTED))
def adapter(request):
    return request.param


@pytest.fixture
def browser(adapter):
    clients = []

    def new(kind=adapter):
        httpx = pytest.importorskip("httpx")
        if kind == "standalone":
            client = httpx.Client(base_url=ORIGIN, headers=HEADERS, transport=httpx.MockTransport(_standalone))
        else:
            pytest.importorskip("fastapi")
            from fastapi.testclient import TestClient
            from api.main import app
            # No lifespan context — service warmup would start the GPU stack.
            client = TestClient(app, base_url=ORIGIN, headers=HEADERS)
        clients.append(client)
        return client

    yield new
    for client in clients:
        client.close()


@pytest.fixture
def database(tmp_path, monkeypatch):
    path = tmp_path / "private.sqlite"
    monkeypatch.setenv("WC_GOOGLE_CLIENT_ID", CLIENT_ID)
    monkeypatch.setenv("WC_PUBLIC_ORIGIN", ORIGIN)
    monkeypatch.setenv("WC_ACCOUNT_DB", str(path))
    return path


@pytest.fixture
def issue(database, monkeypatch):
    issued = {}

    def verify(credential, audience):
        assert audience == CLIENT_ID
        if credential not in issued:
            raise accounts.Denied(401)
        return issued[credential]

    def token(challenge, subject="owner", **overrides):
        value = f"synthetic-credential-{len(issued)}"
        issued[value] = {
            "sub": subject, "name": "Имя пользователя", "aud": CLIENT_ID,
            "iss": "https://accounts.google.com", "nonce": challenge,
            "exp": int(time.time()) + 300, **overrides,
        }
        return value

    monkeypatch.setattr(accounts, "_verify", verify)
    return token


def _secure_cookie(response, name):
    values = [h for h in response.headers.get_list("set-cookie") if h.startswith(name + "=")]
    assert len(values) == 1
    parts = values[0].split("; ")[1:]
    assert {"Secure", "HttpOnly", "Path=/", "SameSite=Strict"} <= set(parts)
    assert not any(p.lower().startswith("domain=") for p in parts)


def _bootstrap(client):
    response = client.post(ACCOUNT + "bootstrap", json={})
    assert response.status_code == 200 and response.headers["cache-control"] == "no-store"
    data = response.json()
    if data["mode"] == "login":
        assert data["clientId"] == CLIENT_ID and data["nonce"]
        assert "state" not in data and "csrf" not in data
        _secure_cookie(response, accounts.CHALLENGE)
    return data


def _login(client, issue, owner="owner"):
    entry = _bootstrap(client)
    assert entry["mode"] == "login"
    credential = issue(entry["nonce"], owner)
    response = client.post(ACCOUNT + "google", json={"credential": credential})
    assert response.status_code == 200 and response.json() == {"ok": True}
    _secure_cookie(response, accounts.SESSION)
    assert accounts.CHALLENGE not in client.cookies
    data = _bootstrap(client)
    assert data["mode"] == "account" and data["name"] == "Имя пользователя"
    assert data["expires"] > time.time() and data["csrf"]
    assert credential not in str(data) and client.cookies[accounts.SESSION] not in str(data)
    client.headers["X-WC-CSRF"] = data["csrf"]
    return data


def _state(word="fog"):
    return {
        "items": [{"id": "a", "parent_id": None, "kind": "words", "intent": "book_vocab",
                   "words": [word], "scope": {"intent": "book_vocab", "book_id": "PG345"},
                   "action": "query", "question": "Слова книги", "answer_md": f"**{word}**",
                   "tables": [{"tool": "book_vocab", "columns": ["word", "count"], "rows": [[word, 7]]}]}],
        "activeId": "a", "selected": [word], "collections": [{"name": "Лексика", "words": [word]}],
    }


def _save(client, state, revision=0):
    return client.post(ACCOUNT + "notebook", json={"state": state, "revision": revision})


def test_logout_revokes_cookie_but_the_notebook_survives_new_login(browser, issue, database):
    client = browser()
    first = _login(client, issue)
    assert first["revision"] == 0 and first["state"] is None
    assert _save(client, _state()).json() == {"revision": 1}
    session = client.cookies[accounts.SESSION]
    raw = database.read_bytes()
    assert session.encode() not in raw and b"synthetic-credential-" not in raw
    response = client.post(ACCOUNT + "logout", json={})
    assert response.status_code == 200 and accounts.SESSION not in client.cookies
    assert "Max-Age=0" in response.headers["set-cookie"]
    assert client.post(ACCOUNT + "logout", json={},
                       headers={"Cookie": f"{accounts.SESSION}={session}"}).status_code == 401
    second = _login(client, issue)
    assert second["csrf"] != first["csrf"] and client.cookies[accounts.SESSION] != session
    assert second["revision"] == 1 and second["state"] == _state()


def test_cross_adapter_revision_and_distinct_subjects_with_identical_names(browser, issue, adapter):
    a = browser()
    b = browser("standalone" if adapter == "api" else "api")
    other = browser()
    _login(a, issue, "first")
    _login(b, issue, "first")
    _login(other, issue, "second")
    assert _save(a, _state("sea")).json() == {"revision": 1}
    assert _bootstrap(other)["state"] is None
    assert _save(other, _state("river")).json() == {"revision": 1}
    conflict = _save(b, _state("sky"))
    assert conflict.status_code == 409 and conflict.json() == {}
    assert _bootstrap(b)["state"] == _state("sea")
    assert _save(b, _state("sky"), 1).json() == {"revision": 2}
    assert _bootstrap(a)["state"] == _state("sky")
    assert _bootstrap(other)["state"] == _state("river")
    assert a.post(ACCOUNT + "logout", json={}).status_code == 200
    assert _bootstrap(b)["revision"] == 2 and _bootstrap(other)["revision"] == 1


def test_only_one_concurrent_writer_can_advance_the_same_revision(browser, issue):
    phones = [browser(), browser()]
    for client in phones:
        assert _login(client, issue)["revision"] == 0
    docs = [_state("fog"), _state("sea")]
    gate = threading.Barrier(2, timeout=5)

    def submit(i):
        gate.wait()
        return _save(phones[i], docs[i]).status_code

    with ThreadPoolExecutor(max_workers=2) as pool:
        codes = list(pool.map(submit, range(2)))
    assert sorted(codes) == [200, 409]
    for client in phones:
        saved = _bootstrap(client)
        assert saved["revision"] == 1 and saved["state"] == docs[codes.index(200)]


def test_switching_users_in_one_browser_invalidates_previous_session_headers(browser, issue):
    client = browser()
    old = _login(client, issue, "first")
    assert _save(client, _state("moon")).status_code == 200
    assert client.post(ACCOUNT + "logout", json={}).status_code == 200
    new = _login(client, issue, "second")
    assert new["revision"] == 0 and new["state"] is None
    stale = client.post(ACCOUNT + "notebook", json={"state": _state("moon"), "revision": 0},
                        headers={"X-WC-CSRF": old["csrf"]})
    assert stale.status_code == 403 and _bootstrap(client)["state"] is None
    assert _save(client, _state("sun")).status_code == 200
    assert _login(browser(), issue, "first")["state"] == _state("moon")


def test_challenge_bound_to_browser_and_consumed_even_on_failed_verification(browser, issue):
    client, other = browser(), browser()
    entry = _bootstrap(client)
    credential = issue(entry["nonce"])
    assert other.post(ACCOUNT + "google", json={"credential": credential}).status_code == 401
    for wrong in ("not-a-token", credential):
        response = client.post(ACCOUNT + "google", json={"credential": wrong})
        assert response.status_code == 401 and response.json() == {}
        assert accounts.SESSION not in client.cookies
    proof = _bootstrap(client)
    challenge = client.cookies[accounts.CHALLENGE]
    token = issue(proof["nonce"])
    assert client.post(ACCOUNT + "google", json={"credential": token}).status_code == 200
    replay = other.post(ACCOUNT + "google", json={"credential": token},
                        headers={"Cookie": f"{accounts.CHALLENGE}={challenge}"})
    assert replay.status_code == 401 and accounts.SESSION not in other.cookies


@pytest.mark.parametrize("claims", [
    {"sub": ""}, {"iss": "other"}, {"aud": "other"}, {"azp": "other"},
    {"nonce": "different"}, {"exp": 0}, {"exp": "invalid"},
])
def test_invalid_claims_never_create_a_member(browser, issue, claims, database):
    client = browser()
    credential = issue(_bootstrap(client)["nonce"], **claims)
    response = client.post(ACCOUNT + "google", json={"credential": credential})
    assert response.status_code == 401 and accounts.SESSION not in client.cookies
    with closing(sqlite3.connect(database)) as db:
        assert db.execute("SELECT count(*) FROM members").fetchone()[0] == 0


def test_expired_challenge_and_session(browser, issue, database):
    client = browser()
    credential = issue(_bootstrap(client)["nonce"])
    with closing(sqlite3.connect(database)) as db:
        with db:
            db.execute("UPDATE logins SET expires=0")
        assert client.post(ACCOUNT + "google", json={"credential": credential}).status_code == 401
        _login(client, issue)
        with db:
            db.execute("UPDATE sessions SET expires=0")
    assert _save(client, _state()).status_code == 401
    assert _bootstrap(client)["mode"] == "login"


def test_origin_csrf_and_protected_requests_before_body_processing(browser, issue, adapter):
    client = browser()
    for headers in [{"Origin": "https://another.example"}, {"X-WC-Client": ""}, {"Content-Type": "text/plain"}]:
        assert client.post(ACCOUNT + "bootstrap", json={}, headers=headers).status_code == 403
    for path in (*PROTECTED[adapter], ACCOUNT + "notebook", ACCOUNT + "logout"):
        assert client.post(path, json={}).status_code == 401
    info = _login(client, issue)
    other = _login(browser(), issue)
    assert info["csrf"] != other["csrf"]
    for path in (*PROTECTED[adapter], ACCOUNT + "notebook", ACCOUNT + "logout"):
        for headers in [{"Origin": "https://another.example"}, {"X-WC-CSRF": ""}, {"X-WC-CSRF": other["csrf"]}]:
            assert client.post(path, json={}, headers=headers).status_code == 403
    assert _save(client, _state()).status_code == 200
    if adapter == "api":
        assert client.post("/api/export/xlsx", json={"tables": []}).status_code == 200
        assert client.post("/api/query", json={}).status_code == 422
    else:
        # Chat can be unready. Validation and the warmup guard run after authentication.
        assert client.post("/api/chat", json={}).status_code in (400, 503)
        assert client.get("/admin/bad_answers").status_code == 404


def test_disabled_and_partially_configured_deployments(adapter, browser, database, monkeypatch):
    client = browser()
    monkeypatch.delenv("WC_GOOGLE_CLIENT_ID")
    assert client.post(ACCOUNT + "bootstrap", json={}).status_code == 503
    assert client.post(PROTECTED[adapter][0], json={}).status_code == 503
    monkeypatch.delenv("WC_ACCOUNT_DB")
    assert _bootstrap(client) == {"mode": "local"}
    assert client.post(ACCOUNT + "google", json={}).status_code == 404
    assert accounts.authorize({}) == 200
    assert client.post(PROTECTED[adapter][0], json={}).status_code in (400, 422, 503)
    assert not database.exists()


def test_invalid_documents_cannot_replace_a_readable_notebook(browser, issue):
    client = browser()
    _login(client, issue)
    doc = _state()
    assert _save(client, doc).status_code == 200
    item = doc["items"][0]
    malformed = [
        {"activeId": "missing"}, {"selected": ["absent"]}, {"items": [item, item]},
        {"items": [dict(item, id=f"a{i}") for i in range(151)], "activeId": "a0"},
        {"collections": [{"name": str(i), "words": []} for i in range(51)]},
        {"collections": doc["collections"] * 2}, {"collections": [{"name": "  ", "words": []}]},
        {"items": [dict(item, parent_id="child"), dict(item, id="child", parent_id="a")]},
        *({"items": [{k: v for k, v in item.items() if k != field}]}
          for field in ("parent_id", "action", "intent")),
        *({"items": [dict(item, kind=kind, words=[])], "selected": []} for kind in ("words", "collection")),
        {"items": [dict(item, tables=[{"tool": "t", "columns": ["x"], "rows": [[]]}])]},
        {"items": [dict(item, tables=[{"tool": "t", "columns": ["x"], "rows": [[{}]]}])]},
        {"items": [dict(item, tables=[{"tool": "t", "columns": ["x"], "rows": [["я" * 32768]]}])]},
    ]
    for change in malformed:
        assert _save(client, {**doc, **change}, 1).status_code == 400
    for version in (True, -1, "1"):
        assert _save(client, doc, version).status_code == 400
    large = _state()
    large["items"][0]["answer_md"] = "я" * (accounts.MAX_STATE // 2)
    assert _save(client, large, 1).status_code == 413
    saved = _bootstrap(client)
    assert saved["state"] == doc and saved["revision"] == 1


def test_document_limit_counts_compact_utf8_without_cutting_off_a_branch(browser, issue):
    client = browser()
    _login(client, issue)
    doc = _state()
    item = doc["items"][0]
    item["parent_id"] = "already-pruned"
    doc["items"].append(dict(item, id="child", parent_id="a", action="usage"))
    doc["activeId"] = "child"
    size = len(json.dumps(doc, ensure_ascii=False, separators=(",", ":")).encode())
    item["answer_md"] += "a" * (accounts.MAX_STATE - size)
    assert _save(client, doc).status_code == 200
    item["answer_md"] += "b"
    assert _save(client, doc, 1).status_code == 413
    item["answer_md"] = item["answer_md"][:-1]
    saved = _bootstrap(client)
    assert saved["revision"] == 1 and saved["state"] == doc
