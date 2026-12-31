"""First-party Google sessions and versioned per-account notebooks.

No account DB is opened in the private, local-only deployment. With Google
enabled, both HTTP adapters use this module and the same private SQLite
file. Only the immutable Google subject identifies the owner. Never accept a
user ID from the browser and never store an ID token or raw session cookie.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import secrets
import sqlite3
import time
from contextlib import closing, contextmanager
from http.cookies import SimpleCookie, CookieError
from pathlib import Path

MAX_STATE = 2 * 1024 * 1024
_STYLE_RECOVERY_LIMIT = 12
SESSION_TTL = 7 * 86400
LOGIN_TTL = 600
SESSION = "__Host-wordcracker"
CHALLENGE = "__Host-wc-login-"
MAX_CHALLENGES = 5
LOGIN_CAPACITY = 4096
_SCHEMA = """
CREATE TABLE IF NOT EXISTS members (
  subject TEXT PRIMARY KEY, revision INTEGER NOT NULL DEFAULT 0, notebook TEXT
);
CREATE TABLE IF NOT EXISTS logins (
  digest TEXT PRIMARY KEY, nonce TEXT NOT NULL, expires INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS sessions (
  digest TEXT PRIMARY KEY, subject TEXT NOT NULL, csrf TEXT NOT NULL,
  display TEXT NOT NULL, expires INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS sessions_expiry ON sessions(expires);
CREATE INDEX IF NOT EXISTS logins_expiry ON logins(expires);
"""


class Denied(Exception):
    def __init__(self, status=403):
        self.status = status


def enabled():
    return any(k in os.environ for k in ("WC_GOOGLE_CLIENT_ID", "WC_ACCOUNT_DB"))


def _config():
    client = os.getenv("WC_GOOGLE_CLIENT_ID", "")
    origin = os.getenv("WC_PUBLIC_ORIGIN", "https://slovoeb.net")
    db = Path(os.getenv("WC_ACCOUNT_DB", ""))
    if (not re.fullmatch(r"[0-9]+-[A-Za-z0-9_-]+\.apps\.googleusercontent\.com", client)
            or not re.fullmatch(r"https://[A-Za-z0-9.-]+(?::[0-9]{1,5})?", origin)
            or not db.is_absolute() or not db.parent.is_dir()):
        raise Denied(503)
    return client, origin, db


@contextmanager
def _database():
    _, _, path = _config()
    # The private directory must be on a persistent volume outside the
    # corpus, public files and log exports. Both services share this file.
    os.close(os.open(path, os.O_CREAT | os.O_WRONLY, 0o600))
    with closing(sqlite3.connect(path, timeout=5)) as db:
        db.row_factory = sqlite3.Row
        db.executescript(_SCHEMA)
        with db:
            yield db


def _cookie(name, value, age):
    return f"{name}={value}; Secure; HttpOnly; Path=/; SameSite=Strict; Max-Age={age}"


def _cookies(headers):
    jar = SimpleCookie()
    try:
        jar.load(headers.get("cookie", ""))
    except CookieError:
        raise Denied(401) from None
    return jar


def _proof_digest(value):
    if not re.fullmatch(r"[\w-]{43}", value, re.ASCII):
        return ""
    return hashlib.sha256(value.encode()).hexdigest()


def _digest(headers, name):
    cookie = _cookies(headers).get(name)
    return _proof_digest(cookie.value) if cookie else ""


def _challenges(headers):
    # Each page gets its own proof, including two initial requests sent
    # before either tab has received a cookie. The nonce is only a selector.
    return {name[len(CHALLENGE):]: _proof_digest(cookie.value)
            for name, cookie in _cookies(headers).items()
            if re.fullmatch(CHALLENGE + r"[\w-]{43}", name, re.ASCII)}


def _expire_challenges(db, pending):
    db.executemany("UPDATE logins SET expires=0 WHERE digest=? AND nonce=?",
                   ((digest, nonce) for nonce, digest in pending.items()))
    return [_cookie(CHALLENGE + nonce, "", 0) for nonce in pending]


def _expire_sessions(db, now, digest=""):
    # Expired slots hold no account information, even when the next login
    # reuses a different slot. A missing cookie has no valid digest.
    db.execute("UPDATE sessions SET expires=0, subject='', csrf='', display='' "
               "WHERE (expires<=? AND subject!='') OR digest=?", (now, digest))


def _session(db, headers, *, csrf=True):
    row = db.execute("SELECT * FROM sessions WHERE digest=? AND expires>?",
                     (_digest(headers, SESSION), int(time.time()))).fetchone()
    if row is None:
        raise Denied(401)
    if csrf and not secrets.compare_digest(headers.get("x-wc-csrf", "").encode(), row["csrf"].encode()):
        raise Denied()
    return row


def _origin(headers):
    if headers.get("origin") != _config()[1]:
        raise Denied()


def authorize(headers):
    """Gate all chat, feedback and export POSTs before processing their body."""
    if enabled():
        try:
            _origin(headers)
            with _database() as db:
                _session(db, headers)
        except Denied as e:
            return e.status
        except (OSError, sqlite3.Error):
            return 503
    return 200


def _verify(credential, audience):
    from google.auth import exceptions
    from google.auth.transport.requests import Request
    from google.oauth2.id_token import verify_oauth2_token

    transport = Request()

    def fetch(url, **kwargs):
        kwargs["timeout"] = 6
        return transport(url, **kwargs)

    try:
        return verify_oauth2_token(credential, fetch, audience=audience)
    except exceptions.TransportError:
        raise Denied(503) from None
    except (ValueError, TypeError, KeyError, exceptions.GoogleAuthError):
        raise Denied(401) from None


def _restored_notebook(raw):
    """Recover old author scopes in one owner's response, never in SQLite.

    Resolve the original question of this exact result. Neighbours, saved
    tables and answers are not reliable evidence of the selected authors.
    """
    state = json.loads(raw) if raw else None
    items = state.get("items") if isinstance(state, dict) else None
    if not isinstance(items, list) or len(items) > 150:
        return state
    candidates = [
        item for item in reversed(items) if isinstance(item, dict)
        and item.get("intent") in ("author_closest", "author_compare") and item.get("action") == "query"
        and item.get("kind") == "scope" and item.get("words") == []
        and item.get("scope", {}) == {} and isinstance(item.get("question"), str)
        and len(item["question"]) <= 512 and item["question"].strip()
    ]
    if not candidates:
        return state
    # Keep room for the next {state,revision} request. An upgrade must
    # never force the browser to prune another result on its next save.
    available = MAX_STATE - 64 - len(raw.encode())
    if available <= 0:
        return state
    try:
        from scripts.v2.planner.research import recover_comparison_scope, recover_style_scope, validate
    except ImportError:
        return state

    # Both resolvers share one request-local budget. Identical text can
    # identify a single pivot in one card and a pair in another.
    candidates.sort(key=lambda item: item.get("id") != state.get("activeId"))
    resolvers = {"author_closest": recover_style_scope, "author_compare": recover_comparison_scope}
    recovered = {}
    for item in candidates:
        key = item["intent"], item["question"]
        if key not in recovered:
            if len(recovered) >= _STYLE_RECOVERY_LIMIT:
                continue
            recovered[key] = None
            try:
                intent, question = key
                scope = resolvers[intent](question)
                if (not isinstance(scope, dict) or scope.get("intent") != intent
                        or intent == "author_closest" and not scope.get("author_label")):
                    continue
                size = len(_encoded(scope).encode())
                if size > 8000:
                    continue
                validate({"version": 1, "source": {"id": item["id"], "scope": scope, "words": []}})
                recovered[key] = (scope, size)
            except Exception:
                # Optional recovery must not make a saved notebook inaccessible.
                continue
        if recovered[key] is None:
            continue
        scope, size = recovered[key]
        growth = size - 2 if "scope" in item else size + len(',"scope":')
        if growth <= available:
            item["scope"] = scope
            available -= growth
    return state


def _bootstrap(headers, now):
    client, _, _ = _config()
    with _database() as db:
        try:
            row = _session(db, headers, csrf=False)
        except Denied:
            row = None
        if row:
            doc = db.execute("SELECT revision, notebook FROM members WHERE subject=?",
                             (row["subject"],)).fetchone()
            return {"mode": "account", "name": row["display"], "csrf": row["csrf"],
                    "expires": row["expires"], "revision": doc["revision"],
                    "state": _restored_notebook(doc["notebook"])}, []
        # A browser-bound, single-use challenge. Do not keep a bearer token
        # in JS storage or send the Google credential to the chat pipeline.
        proof = secrets.token_urlsafe(32)
        nonce = secrets.token_urlsafe(32)
        db.execute("BEGIN IMMEDIATE")
        _expire_sessions(db, now)
        # Keep the newest live tabs and expire used or evicted proofs.
        # Reopening a page never extends an existing challenge's lifetime.
        pending = _challenges(headers)
        live = []
        for key, digest in pending.items():
            row = db.execute("SELECT expires FROM logins WHERE digest=? AND nonce=? AND expires>?",
                             (digest, key, now)).fetchone()
            if row:
                live.append((row[0], key))
        # For equal expiries the cookie order breaks ties, not the rowid
        # (an older slot might have been reused more recently).
        for _, key in sorted(live, key=lambda pair: pair[0])[-(MAX_CHALLENGES - 1):]:
            pending.pop(key)
        cookies = _expire_challenges(db, pending)
        slot = (_proof_digest(proof), nonce, now + LOGIN_TTL)
        reused = db.execute("UPDATE logins SET digest=?, nonce=?, expires=? WHERE rowid=("
                            "SELECT rowid FROM logins WHERE expires<=? LIMIT 1)", (*slot, now))
        if not reused.rowcount:
            if db.execute("SELECT count(*) FROM logins").fetchone()[0] >= LOGIN_CAPACITY:
                raise Denied(429)
            db.execute("INSERT INTO logins VALUES(?,?,?)", slot)
    cookies.append(_cookie(CHALLENGE + nonce, proof, LOGIN_TTL))
    return {"mode": "login", "clientId": client, "nonce": nonce}, cookies


def _login(headers, body, now):
    client, _, _ = _config()
    credential = body.get("credential")
    if not isinstance(credential, str) or not 1 <= len(credential) <= 16384:
        raise Denied(400)
    pending = _challenges(headers)
    nonce = body.get("nonce")
    if "nonce" not in body and len(pending) == 1:
        nonce = next(iter(pending))
    if not isinstance(nonce, str) or nonce not in pending:
        raise Denied(401)
    # Commit consumption before calling Google, even if verification fails.
    # A failed attempt must leave other tabs' outstanding proofs untouched.
    with _database() as db:
        db.execute("BEGIN IMMEDIATE")
        record = db.execute("UPDATE logins SET expires=0 WHERE digest=? AND nonce=? AND expires>? "
                            "RETURNING nonce", (pending.pop(nonce), nonce, max(now, int(time.time())))).fetchone()
    if record is None:
        raise Denied(401)
    claims = _verify(credential, client)
    subject = claims.get("sub")
    if (not isinstance(subject, str) or not 1 <= len(subject) <= 255
            or claims.get("aud") != client or claims.get("azp", client) != client
            or claims.get("iss") not in ("https://accounts.google.com", "accounts.google.com")
            or claims.get("nonce") != record[0] or type(claims.get("exp")) is not int
            or claims["exp"] <= int(time.time())):
        raise Denied(401)
    display = claims.get("name") or claims.get("given_name") or "Мой аккаунт"
    session = secrets.token_urlsafe(32)
    with _database() as db:
        db.execute("BEGIN IMMEDIATE")
        cookies = _expire_challenges(db, pending)
        db.execute("INSERT OR IGNORE INTO members(subject) VALUES(?)", (subject,))
        _expire_sessions(db, now, _digest(headers, SESSION))
        slot = (_proof_digest(session), subject, secrets.token_urlsafe(32),
                str(display)[:100], now + SESSION_TTL)
        reused = db.execute("UPDATE sessions SET digest=?, subject=?, csrf=?, display=?, expires=? "
                            "WHERE rowid=(SELECT rowid FROM sessions WHERE expires<=? LIMIT 1)", (*slot, now))
        if not reused.rowcount:
            db.execute("INSERT INTO sessions VALUES(?,?,?,?,?)", slot)
    cookies.extend([_cookie(CHALLENGE + nonce, "", 0), _cookie(SESSION, session, SESSION_TTL)])
    return {"ok": True}, cookies


def _encoded(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _valid_cell(v):
    return (v is None or isinstance(v, (str, bool)) or
            isinstance(v, (float, int)) and math.isfinite(v))


def _valid_tables(tables):
    if not isinstance(tables, list) or len(_encoded(tables).encode()) > 65536:
        return False
    for table in tables:
        if not isinstance(table, dict) or not isinstance(table.get("tool"), str):
            return False
        cols, rows = table.get("columns"), table.get("rows")
        if (not isinstance(cols, list) or not cols or not all(isinstance(c, str) for c in cols)
                or not isinstance(rows, list) or any(not isinstance(r, list)
                    or len(r) != len(cols) or not all(_valid_cell(v) for v in r) for r in rows)):
            return False
    return True


def _save(db, subject, body):
    state, revision = body.get("state"), body.get("revision")
    if type(revision) is not int or not 0 <= revision < 2**53 or not isinstance(state, dict):
        raise Denied(400)
    from scripts.v2.planner.research import validate
    items, lists = state.get("items"), state.get("collections")
    if (not isinstance(items, list) or len(items) > 150 or not isinstance(lists, list)
            or len(lists) > 50 or set(state) - {"reader"} != {"activeId", "items", "collections", "selected"}):
        raise Denied(400)
    if "reader" in state:
        from scripts.v2.planner.research import validate_reader_settings
        validate_reader_settings(state["reader"])
    seen, parents, titles = set(), set(), set()
    active = None
    for item in items:
        if (not isinstance(item, dict) or not isinstance(item.get("question"), str)
                or not isinstance(item.get("answer_md"), str)
                or not isinstance(item.get("action"), str) or not isinstance(item.get("intent"), str)
                or item.get("kind") not in ("scope", "words", "collection")
                or item["kind"] != "scope" and not item.get("words")
                or "tables" in item and not _valid_tables(item["tables"])
                or "parent_id" not in item):
            raise Denied(400)
        src = {k: item.get(k) for k in ("id", "scope", "words")}
        validate({"version": 1, "source": src})
        parent = item["parent_id"]
        if parent is not None:
            if not isinstance(parent, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", parent):
                raise Denied(400)
            parents.add(parent)
        if src["id"] in seen or src["id"] in parents or len(_encoded(src["scope"]).encode()) > 8000:
            raise Denied(400)
        seen.add(src["id"])
        if src["id"] == state["activeId"]:
            active = src
    if state["activeId"] is not None and active is None:
        raise Denied(400)
    validate({"version": 1, "source": active, "selected": state["selected"]})
    for row in lists:
        if not isinstance(row, dict) or not isinstance(row.get("name"), str) or not 1 <= len(row["name"]) <= 80:
            raise Denied(400)
        name = row["name"]
        if not name.strip() or name.strip() != name or re.search(r"[\x00-\x1f\x7f]", name) or name in titles:
            raise Denied(400)
        titles.add(name)
        validate({"version": 1, "source": {"id": "list", "scope": {}, "words": row.get("words")}})
    raw = _encoded(state)
    if len(raw.encode()) > MAX_STATE:
        raise Denied(413)
    changed = db.execute("UPDATE members SET notebook=?, revision=revision+1 WHERE subject=? AND revision=?",
                         (raw, subject, revision))
    if changed.rowcount != 1:
        raise Denied(409)
    return {"revision": revision + 1}


def handle(path, headers, raw):
    """Return (status, JSON object, Set-Cookie values). HTTP adapters never log raw."""
    now = int(time.time())
    try:
        if not enabled():
            return (200, {"mode": "local"}, []) if path == "bootstrap" else (404, {}, [])
        _origin(headers)
        if (headers.get("x-wc-client") != "1"
                or headers.get("content-type", "").split(";")[0].lower() != "application/json"):
            raise Denied()
        body = json.loads(raw)
        if not isinstance(body, dict):
            raise Denied(400)
        if path == "bootstrap":
            data, cookies = _bootstrap(headers, now)
        elif path == "google":
            data, cookies = _login(headers, body, now)
        else:
            with _database() as db:
                db.execute("BEGIN IMMEDIATE")
                session = _session(db, headers)
                if path == "logout":
                    _expire_sessions(db, now, session["digest"])
                    data, cookies = {"ok": True}, [_cookie(SESSION, "", 0)]
                elif path == "notebook":
                    data, cookies = _save(db, session["subject"], body), []
                else:
                    raise Denied(404)
        return 200, data, cookies
    except Denied as e:
        return e.status, {}, []
    except (TypeError, ValueError, RecursionError, OverflowError):
        return 400, {}, []
    except (sqlite3.Error, OSError, ImportError):
        return 503, {}, []
