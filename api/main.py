"""wordcracker-api — FastAPI service for the S6 web UI.

Separate service from chat_server (:8890): same image/venv, own container
(`wordcracker-api`, :8000). Контракт и SSE-протокол — docs/webapp.md.

Key rules (plan.md §3, CLAUDE.md «Web app»):
  - SSE via EventSourceResponse over a SYNC generator — FastAPI runs it in
    the threadpool, the event loop stays free;
  - NO GZipMiddleware on the SSE route (it breaks streaming);
  - /api/health is pure liveness (docker healthcheck target) — it must NOT
    probe Ollama, or an Ollama restart drags the api into a restart loop;
    /api/ready is the readiness probe (Ollama + Chroma), for operators;
  - api routes are registered BEFORE the static mount on "/";
    no SPA catch-all in S6 (single screen, no client router).
"""
from __future__ import annotations

import logging
import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path

import anyio
import requests as _requests
from fastapi import FastAPI, Request
from scripts import accounts
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

# fastapi>=0.135 ships fastapi.sse; older pins fall back to sse-starlette.
# Which one won is recorded in decisions.md D17 and surfaced on
# /api/health for operators. NB the two APIs differ: fastapi.sse encodes
# in the routing layer (we pre-format frames via format_sse_event and
# stream bytes), sse-starlette consumes ServerSentEvent objects.
try:
    from fastapi.sse import EventSourceResponse, format_sse_event  # type: ignore
    SSE_IMPL = "fastapi.sse"

    def _sse_response(frames, cancel):
        """frames: iterable of (event_name, json_payload_str)."""
        def gen():
            for event, payload in frames:
                yield format_sse_event(event=event, data_str=payload)
        return _QueryResponse(gen(), cancel)
except ImportError:  # pragma: no cover - depends on installed fastapi
    from sse_starlette.sse import EventSourceResponse, ServerSentEvent
    SSE_IMPL = "sse-starlette"

    def _sse_response(frames, cancel):
        def gen():
            for event, payload in frames:
                yield ServerSentEvent(event=event, data=payload)
        return _QueryResponse(gen(), cancel)

from scripts.api_loop import stream_answer
from scripts.chat_input import MAX_QUESTION_CHARS, clean_history, clean_text
from scripts.json_output import public_json
from scripts.v2.__version__ import ANALYTICS_VERSION
from api.export import safe_filename, tables_to_xlsx

log = logging.getLogger("wordcracker.api")

OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://ollama:11434")
CORS_ORIGINS = [o.strip() for o in os.environ.get(
    "WC_API_CORS_ORIGINS", "http://localhost:5173").split(",") if o.strip()]
WEB_DIST = Path(os.environ.get("WC_WEB_DIST", "web/dist"))

# ---------- warmup ----------

_warm = {"embedder": False}


def _warmup() -> None:
    """Pre-load ChromaDB + the query embedder (CUDA, CPU-fallback — see
    rag_tools._resolve_embedder_device) so the first user query doesn't
    pay the ~30s cold cost. Mirrors chat_server's startup warmup."""
    from scripts.v2.search_startup import warm_index, warm_reranker
    _warm["embedder"] = False
    try:
        warm_index()
    except Exception:
        log.exception("warmup failed while opening the search index")
        return
    try:
        warm_reranker()
    except Exception:
        # Optional reranking must not block lexical and semantic search.
        log.exception("optional reranker warmup failed")
    _warm["embedder"] = True
    log.info("warmup: index and query embedder ready")


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    threading.Thread(target=_warmup, daemon=True, name="api-warmup").start()
    yield


app = FastAPI(title="wordcracker-api", version=ANALYTICS_VERSION,
              lifespan=_lifespan)


@app.exception_handler(RequestValidationError)
async def invalid_input(_request, _error):
    # Default error responses echo rejected input, including lone surrogate
    # codepoints that cannot even be encoded into a UTF-8 JSON response.
    return JSONResponse(status_code=422, content={"detail": "Проверьте формат и размер запроса."})

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def account_gate(request: Request, call_next):
    if request.method == "POST" and request.url.path in ("/api/query", "/api/export/xlsx"):
        status = await anyio.to_thread.run_sync(accounts.authorize, request.headers)
        if status != 200:
            return JSONResponse({}, status_code=status)
    return await call_next(request)


@app.post("/api/account/{operation}")
async def account(operation: str, request: Request):
    limit = accounts.MAX_STATE + 256 if operation == "notebook" else 24576
    raw = bytearray()
    async for chunk in request.stream():
        if len(raw) + len(chunk) > limit:
            return JSONResponse({}, status_code=413)
        raw.extend(chunk)
    status, data, cookies = await anyio.to_thread.run_sync(
        accounts.handle, operation, request.headers, bytes(raw))
    response = JSONResponse(data, status_code=status, headers={"Cache-Control": "no-store"})
    for cookie in cookies:
        response.headers.append("set-cookie", cookie)
    return response


# ---------- health / ready ----------

@app.get("/api/health")
def health() -> dict:
    """Pure liveness — docker healthcheck. Never probes Ollama (Q3)."""
    return {"ok": True, "version": ANALYTICS_VERSION, "sse": SSE_IMPL}


@app.get("/api/ready")
def ready():
    """Readiness: Ollama reachable + embedder/Chroma warm. 503 until both.
    NOT wired into the docker healthcheck (restart-loop hazard, Q3)."""
    ollama_ok = False
    try:
        ollama_ok = _requests.get(f"{OLLAMA_HOST}/api/tags", timeout=2).ok
    except Exception:
        pass
    body = {"ready": bool(ollama_ok and _warm["embedder"]),
            "ollama": ollama_ok, "embedder": _warm["embedder"]}
    return JSONResponse(body, status_code=200 if body["ready"] else 503)


# ---------- query (SSE) ----------

class _QueryResponse(EventSourceResponse):
    def __init__(self, content, cancel):
        super().__init__(content, headers={"X-Accel-Buffering": "no", "Cache-Control": "no-store"})
        self.cancel = cancel

    async def __call__(self, scope, receive, send):
        # The POST body is fully read. Watch for disconnect independently of
        # next() in the worker thread, which can block until the model replies.
        # ASGI 2.4+ streaming responses may never call receive themselves.
        async with anyio.create_task_group() as tasks:
            async def watch():
                while (await receive())["type"] != "http.disconnect":
                    pass
                self.cancel.set()
                tasks.cancel_scope.cancel()

            tasks.start_soon(watch)
            try:
                # Only the watcher reads the socket. Cancellation stops any
                # framework listener along with the streaming task.
                await super().__call__(scope, anyio.sleep_forever, send)
            finally:
                self.cancel.set()
                tasks.cancel_scope.cancel()


class QueryBody(BaseModel):
    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)
    data_only: bool = False
    history: list[dict] | None = None
    research: dict | None = None

    @field_validator("research")
    @classmethod
    def check_research(cls, value):
        from scripts.v2.planner.research import validate
        validate(value)
        return value


    @field_validator("question")
    @classmethod
    def check_question(cls, text):
        question = clean_text(text)
        if not question:
            raise ValueError("empty question")
        return question


@app.post("/api/query")
def query(body: QueryBody):
    cancel = threading.Event()

    def frames():
        for ev in stream_answer(body.question, data_only=body.data_only,
                                cancel_event=cancel,
                                history=clean_history(body.history),
                                **({"research": body.research} if body.research is not None else {})):
            yield ev["event"], public_json(ev["data"])
    return _sse_response(frames(), cancel)


# ---------- xlsx export ----------

class ExportBody(BaseModel):
    tables: list[dict]
    filename: str | None = None


@app.post("/api/export/xlsx")
def export_xlsx(body: ExportBody):
    content = tables_to_xlsx(body.tables)
    fname = safe_filename(body.filename)
    return Response(
        content=content,
        media_type=("application/vnd.openxmlformats-officedocument"
                    ".spreadsheetml.sheet"),
        headers={"Content-Disposition": f'attachment; filename="{fname}"'},
    )


# ---------- static frontend (registered LAST — after all /api routes) ----------

if WEB_DIST.is_dir():
    app.mount("/", StaticFiles(directory=str(WEB_DIST), html=True),
              name="web")
else:  # dev: Vite dev server on :5173 serves the UI, CORS points here
    @app.get("/")
    def index_stub() -> dict:
        return {"service": "wordcracker-api", "ui": "not built",
                "hint": "npm run dev in web/ (Vite :5173) or build web/dist"}
