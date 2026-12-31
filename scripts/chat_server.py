#!/usr/bin/env python3
"""
chat_server.py — minimal web chat for the wordcracker LLM agent.

Lives inside the gutenberg-lab container so it has direct access to
rag_query.ask, ChromaDB and the SPGC dump. The HTML page keeps history
in localStorage on the client side; the server is stateless.

Routes:
  GET  /                — chat HTML
  POST /api/chat        — body: {"question": str, "history": [...]} → {"answer", "tool_calls", ...}
  GET  /api/tools       — list of available tools (for the UI)
  GET  /health          — "ok"

Run inside the container (via docker compose):
  python /workspace/scripts/chat_server.py --port 8890
"""
import argparse
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root for scripts.v2.*
from scripts import accounts
from scripts.chat_input import (
    MAX_HISTORY_TURNS, MAX_HISTORY_BYTES, MAX_QUESTION_CHARS,
    clean_text, clean_history,
)
from scripts.json_output import public_json
from rag_query import ASSISTANT_NAME
from rag_query import TOOLS_SPEC  # combined rag_tools + learning_tools

# S-B8 readiness gate. /health answers 200 for *liveness* as soon as the
# socket binds, but reports `ready: false` until _warmup() finishes loading the
# heavy models (chroma+embedder, BGE reranker, spaCy/ollama) in a background
# thread. The deploy gate (compose healthcheck + predeploy wait_for_health)
# waits for ready=true before firing probes, so the post-deploy probe still
# runs warm — without warmup blocking the bind. The heavy-model loads ARE the
# readiness definition; only the per-tool result-warming dispatch() calls are
# the dead-weight S-P2c trims. See docs/v2/decisions.md → S-B8.
_READY = threading.Event()

# v2 engine — lazy-imported on first request. Lazy because import cost
# is non-trivial (ChromaDB + SentenceTransformer pull in) and we don't
# want it on the `/health` and `/api/tools` paths.
#
# T1 (D-P1-5, 2026-05-23) — the v1 engine branch and the WC_DEFAULT_ENGINE
# / WC_ALLOW_ENGINE_OVERRIDE selection were removed. v2 is the only path.
# If the lazy import fails, chat requests surface a 500 — same behaviour
# the original `_v2_engine` had on import error, only without the silent
# v1 fallback.
_V2_ENGINE = {"ask": None, "ask_stream": None, "loaded": False}


def _v2_engine():
    if _V2_ENGINE["loaded"]:
        return _V2_ENGINE
    try:
        from scripts.v2.rag_v2 import ask as v2_ask, ask_stream as v2_ask_stream
        _V2_ENGINE["ask"] = v2_ask
        _V2_ENGINE["ask_stream"] = v2_ask_stream
    except Exception as e:
        print(f"[chat] v2 engine unavailable: {e}", file=sys.stderr, flush=True)
        _V2_ENGINE["ask"] = None
        _V2_ENGINE["ask_stream"] = None
    _V2_ENGINE["loaded"] = True
    return _V2_ENGINE


def ask(question, history=None, **kw):
    v2 = _v2_engine()
    if v2["ask"] is None:
        raise RuntimeError("v2 engine failed to load; see startup logs")
    return v2["ask"](question, history=history, **kw)


def ask_stream(question, history=None, **kw):
    v2 = _v2_engine()
    if v2["ask_stream"] is None:
        raise RuntimeError("v2 engine failed to load; see startup logs")
    yield from v2["ask_stream"](question, history=history, **kw)

# Adversarial-input caps. Normal chat traffic doesn't come anywhere near
# these — they exist to bound damage from malicious / mistaken clients
# (multi-MB payloads, 1000-message histories, recursive JSON, prompt
# injection via giant context bombs).
MAX_PAYLOAD_BYTES   = 64 * 1024     # ~64 KB request body
# v5 Phase 5 P8 — client-side composer cap. Closes B-R14-17: oversized
# request used to poison localStorage history → next normal request also
# got HTTP 400. Now composer refuses before send; nothing poisons history.
COMPOSER_MAX_BYTES  = 8 * 1024      # 8 KB / ~4000-5000 UTF-8 chars

PAGE = r"""<!doctype html>
<html lang=ru>
<head>
<meta charset=utf-8>
<meta name="viewport" content="width=device-width,initial-scale=1">
<link rel="stylesheet" href="/account.css">
<link rel="stylesheet" href="/research.css">
<title>__ASSISTANT_NAME__ · wordcracker</title>
<style>
  :root { color-scheme: dark; }
  body { font-family: ui-sans-serif, system-ui, -apple-system, sans-serif;
         background:#1c1f24; color:#eaeaea; margin:0;
         display:flex; flex-direction:column; height:100vh; height:100dvh; }
  header { position:relative; padding:12px 18px; border-bottom:1px solid #2f343c; display:flex;
           align-items:center; gap:12px; }
  header h1 { margin:0; font-size:16px; }
  header .meta { color:#888; font-size:12px; }
  .pill { background:#262a31; padding:2px 8px; border-radius:10px; font-size:11px; color:#7ed321; }
  #log { flex:1; overflow-y:auto; padding:16px 18px; }
  .msg { margin-bottom:14px; }
  .msg.user { color:#a0c4ff; }
  .msg.user::before { content:"› "; color:#557; }
  .msg.assistant { background:#262a31; border-left:3px solid #50e3c2;
                   padding:10px 14px; border-radius:6px; }
  .msg.error { background:#3b1f22; border-left:3px solid #e05a5a; padding:10px 14px; }
  .meta-row { color:#b0bac8; font-size:11px; margin-top:6px; font-variant-numeric:tabular-nums; }
  details.trace { margin-top:8px; color:#b0bac8; font-size:12px; }
  details.trace summary { cursor:pointer; user-select:none; }
  details.trace pre { background:#1a1d22; padding:8px; border-radius:4px;
                      overflow-x:auto; font-size:11px; max-height:200px; }
  .live-status { color:#b7bec8; font-size:13px; padding:6px 0; }
  .live-status .steps { max-height:9rem; overflow:auto; margin-top:6px; }
  .live-status .think, .live-status .plan { overflow-wrap:anywhere; }
  .live-status .row { display:flex; gap:8px; align-items:baseline; margin-bottom:4px;
                      font-family:ui-monospace,monospace; font-size:12px; }
  .live-status .row .ico { width:18px; }
  .live-status .row.run    .ico::after { content:"⏳"; animation:spin 1.5s linear infinite; display:inline-block; }
  .live-status .row.ok     .ico::after { content:"✅"; }
  .live-status .row.fail   .ico::after { content:"❌"; }
  .live-status .row .args  { color:#bbc2cd; overflow-wrap:anywhere; }
  .live-status .row .ms    { margin-left:auto; font-variant-numeric:tabular-nums; }
  .live-status .row.fail, .partial-note { color:#ffc172; }
  .msg.assistant.partial { border-color:#ffc172; }
  .live-status .iter       { color:#50e3c2; font-size:11px; margin-top:6px; }
  .live-status .think      { color:#50e3c2; }
  .live-status .think::after { content:"…"; animation:dots 1.2s steps(4) infinite; }
  /* Sprint 10: badges shown next to the assistant bubble */
  .badges { display:flex; gap:6px; margin-top:6px; flex-wrap:wrap; font-size:11px; }
  .badge { padding:2px 7px; border-radius:9px; font-variant-numeric:tabular-nums; }
  .badge.critic.ok    { background:#1e3a2e; color:#7ed321; }
  .badge.critic.warn  { background:#3a3320; color:#e0a04e; }
  .copy-btn, .flag-btn { background:transparent; color:#bbc3ce; border:1px solid #414751;
                   font-size:11px; padding:2px 8px; border-radius:4px; cursor:pointer; }
  .copy-btn:hover { color:#eaeaea; border-color:#50e3c2; }
  .flag-btn:hover { color:#e08080; border-color:#7a3a3a; }
  .flag-btn:disabled { opacity:0.6; cursor:wait; }
  .flag-btn-sent { color:#7ed321 !important; border-color:#1e3a2e !important; }
  /* Sprint 11.5 retry-with-scope button — shown when planner asked clarify */
  .retry-scope   { background:transparent; color:#a0c4ff; border:1px solid #2d3a4d;
                   font-size:11px; padding:2px 8px; border-radius:4px; cursor:pointer;
                   margin-top:6px; }
  .retry-scope:hover { color:#eaeaea; border-color:#a0c4ff; }
  #service-info { color:#a5acb7; }
  #service-info summary { cursor:pointer; }
  #stats-footer { position:absolute; z-index:12; left:12px; top:calc(100% - 4px);
                  padding:14px; background:#20252d; color:#b8c1cb; max-width:calc(100vw - 58px);
                  border:1px solid #3e4753; border-radius:8px; font-size:12px;
                  box-shadow:0 6px 16px #0003; display:grid; gap:8px; }
  #stats-footer .stat-val { color:#a0c4ff; }
  #stats-footer .stat-warn { color:#ffcc8e; }
  @keyframes dots { 0% { content:""; } 25% { content:"."; } 50% { content:".."; } 75% { content:"..."; } }
  @keyframes spin { to { transform: rotate(360deg); } }
  table { border-collapse:collapse; margin:8px 0; }
  th, td { border:1px solid #3a3f48; padding:4px 10px; text-align:left; }
  th { background:#2f343c; }
  code { background:#1a1d22; padding:1px 4px; border-radius:3px; font-size:90%; }
  pre  { background:#1a1d22; padding:8px; border-radius:4px; overflow-x:auto; }
  form { display:flex; gap:8px; padding:12px 18px; border-top:1px solid #2f343c;
         background:#161a1f; }
  textarea { min-width:0; flex:1; background:#1a1d22; color:#eaeaea; border:1px solid #2f343c;
             border-radius:4px; padding:8px 10px; font-family:inherit; resize:none;
             min-height:42px; max-height:200px; }
  button { background:#50e3c2; border:0; color:#0a0c10; font-weight:600;
           padding:0 18px; border-radius:4px; cursor:pointer; }
  button:disabled { opacity:0.5; cursor:wait; }
  button.secondary { background:transparent; color:#bbc3ce; border:1px solid #414751;
                     font-weight:normal; padding:0 12px; }
  a { color:#7ed321; }
  .hint { color:#666; font-size:12px; padding:0 18px 8px 18px; }
  /* v2.5 demo polish: clickable suggestion chips on empty chat */
  /* v2.8 — chips stay visible после первого submit (collapsed by default) */
  #suggestions { padding:14px 18px 10px 18px; display:flex; flex-wrap:wrap;
                 gap:8px; }
  #suggestions .chip { background:#262a31; color:#a0c4ff;
                       border:1px solid #2f343c; padding:6px 12px;
                       border-radius:14px; font-size:13px;
                       cursor:pointer; transition:all 0.15s; }
  #suggestions .chip:hover { background:#2d3a4d; border-color:#a0c4ff;
                              color:#eaeaea; }
  #suggestions h3 { margin:0 0 8px 0; width:100%; font-size:12px;
                    color:#888; font-weight:normal; text-transform:uppercase;
                    letter-spacing:0.5px; }
  #suggestions.collapsed { padding:6px 18px 0 18px; }
  #suggestions.collapsed > div { display:none; }
  #suggestions.collapsed::before { content:"💡 примеры запросов"; color:#666;
                                    font-size:12px; cursor:pointer; }
  #suggestions.collapsed:hover::before { color:#a0c4ff; }
  /* Sprint 18 — pure-CSS auto-hide when any message is in the log.
     Bullets through history-state edge cases (page load before localStorage
     hydration, manual clear+immediate-submit, browser cache of old JS).
     Sibling selector — relies on #log and #suggestions being adjacent.
     `force-show` class overrides for the user's manual expand. */
  #log:not(:empty) ~ #suggestions:not(.force-show) { display:none; }
  #suggestions:empty { display:none; padding:0; }
  /* Tiny expand button that lives next to clear in the header */
  .show-hints-btn { background:transparent; border:1px solid #2f343c;
                    color:#bbc3ce; padding:3px 10px; border-radius:12px;
                    font-size:11px; cursor:pointer; }
  .show-hints-btn:hover { color:#a0c4ff; border-color:#a0c4ff; }
  /* v2.8 progressive help overlay — appears after 3 consecutive clarify */
  #help-overlay { position:fixed; bottom:80px; right:24px; max-width:340px;
                  background:#262a31; border:1px solid #50e3c2;
                  border-left-width:3px; border-radius:6px;
                  padding:14px 16px; color:#eaeaea; font-size:13px;
                  box-shadow:0 4px 16px rgba(0,0,0,0.4); z-index:50;
                  display:none; }
  #help-overlay h4 { margin:0 0 8px 0; color:#50e3c2; font-size:14px; }
  #help-overlay .ex { color:#a0c4ff; font-family:ui-monospace,monospace;
                       font-size:12px; padding:2px 0; cursor:pointer; }
  #help-overlay .ex:hover { color:#eaeaea; }
  #help-overlay .close { position:absolute; top:6px; right:10px;
                         color:#666; cursor:pointer; font-size:18px; }
  #help-overlay .close:hover { color:#eaeaea; }
  /* v2.5 onboarding overlay (first-visit only) */
  #onboarding-overlay { position:fixed; inset:0; background:rgba(0,0,0,0.8);
                        z-index:100; display:flex; align-items:center;
                        justify-content:center; }
  #onboarding-card { background:#1c1f24; border:1px solid #2f343c;
                     border-radius:8px; padding:28px 32px; max-width:560px;
                     box-shadow:0 8px 32px rgba(0,0,0,0.5); }
  #onboarding-card h2 { margin:0 0 16px 0; color:#50e3c2; font-size:18px; }
  #onboarding-card p { margin:8px 0; color:#d0d0d0; font-size:14px;
                       line-height:1.5; }
  #onboarding-card .feat { margin:10px 0; padding-left:0; color:#a0c4ff;
                           font-size:13px; }
  #onboarding-card .feat::before { content:"✓ "; color:#7ed321;
                                    margin-right:4px; }
  #onboarding-card .actions { margin-top:20px; display:flex; gap:10px;
                              justify-content:flex-end; }
  #onboarding-card button { background:#50e3c2; color:#0a0c10;
                            font-weight:600; padding:8px 20px;
                            border:0; border-radius:4px; cursor:pointer; }
  #onboarding-card button:hover { background:#7ee3c8; }
  #log {min-height:0;overflow-wrap:anywhere}
  .msg {overflow-x:auto}
  /* Keep words and numeric values intact. Scroll wide tables inside the
     message instead of breaking a count across several lines. */
  .msg table {display:block; overflow-x:auto; max-width:100%; overflow-wrap:normal}
  .msg :is(td, th) {font-variant-numeric:tabular-nums}
  @media(max-width:740px) {
    header h1 {font-size:14px}
    header h1 span {display:none}
    .badges button, details.trace summary {padding-block:6px}
    header {gap:5px; padding:9px 8px; flex-wrap:wrap}
    header button, header .show-hints-btn, header button.secondary {padding:4px 7px; font-size:12px}
    #f button {padding-inline:10px}
    #stats-footer {overflow-wrap:anywhere}
    #log, #f {padding:8px}
    .msg.assistant {padding:8px}
    #onboarding-card {max-height:80dvh; overflow:auto}
    #suggestions {max-height:28dvh; overflow:auto}
  }
</style>
</head>
<body class=wc-pending>
<div id=wc-gate role=status>Открываю блокнот…</div>
<div id=wc-account></div>
<div id=onboarding-overlay style="display:none;">
  <div id=onboarding-card>
    <h2>Привет, я Словоёб</h2>
    <p>Помогаю искать и сравнивать книги из корпуса Project Gutenberg по смыслу и по словам.</p>
    <p>Что умею:</p>
    <div class=feat>Стилометрия: фирменные слова автора, сравнение, кто на кого похож</div>
    <div class=feat>Книги: уровень сложности, архаизмы, эмоциональный профиль</div>
    <div class=feat>Слова: контексты, collocates, этимология (Wiktionary), эпохи</div>
    <div class=feat>Лексика для изучения: B1/B2/C1, экспорт в Anki</div>
    <div class=feat>Топ-листы: по странам, скачиваниям, токенам</div>
    <p style="margin-top:14px;">Спрашивай по-русски или по-английски. Можно начать с подсказок ниже — они кликабельны.</p>
    <div class=actions>
      <button onclick="dismissOnboarding()">поехали</button>
    </div>
  </div>
</div>
<header>
  <h1>__ASSISTANT_NAME__<span> · wordcracker</span></h1>
  <details class=meta id=service-info>
    <summary title="__VERSION_TOOLTIP__">Версия</summary>
    <div id=stats-footer>
      <span class=stat-val>__VERSION_DISPLAY__</span>
      <span>Запросов <b id=stat-total>—</b></span>
      <span>Среднее время <b id=stat-avg>—</b></span>
      <span>Кэш <b id=stat-cache>—</b></span>
      <span>Замечания <b id=stat-critic>—</b></span>
    </div>
  </details>
  <span style="flex:1"></span>
  <button class="show-hints-btn" type=button onclick="toggleHints()"
          title="показать примеры запросов">Примеры</button>
  <button class=secondary type=button onclick="clearHistory()">Очистить</button>
</header>
<div id=research></div>
<div id=log></div>
<div id=suggestions></div>
<div id=help-overlay>
  <span class=close onclick="dismissHelp()">×</span>
  <h4>Не понимаю. Попробуй так:</h4>
  <div class=ex onclick="useExample('фирменные слова Doyle')">фирменные слова Doyle</div>
  <div class=ex onclick="useExample('уровень сложности Pride and Prejudice')">уровень сложности Pride and Prejudice</div>
  <div class=ex onclick="useExample('что у тебя с копирайтом')">что у тебя с копирайтом</div>
  <div class=ex onclick="useExample('этимология слова sword')">этимология слова sword</div>
</div>
<form id=f>
  <textarea id=q placeholder="Ctrl+Enter — отправить" autofocus></textarea>
  <button id=send>Отправить</button>
  <button id=cancel type=button hidden>Стоп</button>
</form>
<script src="https://cdn.jsdelivr.net/npm/markdown-it@15.2.2/dist/browser/markdown-it.umd.min.js"
        integrity="sha384-K4ueYKd4VOZxiQUemn/SRdg25iLyQSuNqBWsLdFa9pA5w6zZWGJvQNhknS/LGSjZ"
        crossorigin="anonymous" referrerpolicy="no-referrer"></script>
<script src="/notebook.js"></script>
<script src="/research.js"></script>
<script src="/account.js"></script>
<script>
WCAccount.start("wc-chat-notebook-v1", (notebook, signedIn) => {
const log = document.getElementById('log');
const q   = document.getElementById('q');
const send = document.getElementById('send');
const cancel = document.getElementById('cancel');
let activeRequest = null;
cancel.onclick = () => activeRequest?.abort();
const markdown = window.markdownit?.({html: false}).disable('image');
function renderAnswer(element, text) {
  if (markdown) element.innerHTML = markdown.render(text);
  else element.textContent = text;
}
const workspace = WCResearch.mount(document.getElementById("research"), {
  theme:"dark", model:notebook, render:renderAnswer,
  send:(question, action, params) => submit(question, {...notebook.context(question, {action, params}), action, params}),
});
const HKEY = 'wordcracker_chat_history_v1';
// Keep a larger local transcript, but measure each wire request in UTF-8
// bytes including the question and all JSON escapes. Drop whole old turns.
const HIST_MAX_BYTES = 200 * 1024;
const HIST_MAX_TURNS = 50;
const REQUEST_LIMIT = 64 * 1024;
function chatPayload(question, history, research) {
  const wireHistory = WCAccount.requestHistory?.(question, history, research) ?? history;
  const turns = wireHistory.slice(-HIST_MAX_TURNS).map(({role, content}) => ({role, content}));
  let body = JSON.stringify({question, history: turns, research});
  // clean_history uses JSON separators with spaces (+4 per turn).
  while (turns.length && (composerByteSize(body) > REQUEST_LIMIT ||
         composerByteSize(JSON.stringify(turns)) + 4 * turns.length > REQUEST_LIMIT)) {
    turns.splice(0, 2);
    body = JSON.stringify({question, history: turns, research});
  }
  return body;
}

// Reading shared storage on every send could inject another tab's turns.
let transcript = [];
try {
  const saved = signedIn ? WCAccount.history() : JSON.parse(localStorage.getItem(HKEY));
  if (Array.isArray(saved)) {
    for (let i = 1; i < saved.length; i++) {
      const user = saved[i-1], reply = saved[i];
      if (user?.role === 'user' && reply?.role === 'assistant' &&
          typeof user.content === 'string' && user.content.trim() &&
          typeof reply.content === 'string' && reply.content.trim()) {
        transcript.push({role:'user', content:user.content},
          {role:'assistant', content:reply.content, partial:reply.partial === true});
      }
    }
    transcript = transcript.slice(-HIST_MAX_TURNS);
  }
} catch { /* empty transcript */ }
function readSetting(key) {
  try { return localStorage.getItem(key); } catch { return null; }
}
function writeSetting(key, value) {
  try {
    if (value === null) localStorage.removeItem(key);
    else localStorage.setItem(key, value);
  } catch { /* Storage may be disabled. Keep the current tab usable. */ }
}
function loadHistory() {
  return transcript.slice();
}
function _serialize(h) { return JSON.stringify(h); }
function saveHistory(h) {
  // Clip from the oldest end if the serialized history exceeds caps.
  // Keep the most recent turns — they're what the planner / followup
  // inference actually reads.
  let clipped = h;
  if (clipped.length > HIST_MAX_TURNS) {
    clipped = clipped.slice(-HIST_MAX_TURNS);
  }
  let serialized = _serialize(clipped);
  while (composerByteSize(serialized) > HIST_MAX_BYTES && clipped.length > 2) {
    clipped = clipped.slice(2);  // drop oldest user+assistant pair
    serialized = _serialize(clipped);
  }
  transcript = clipped;
  if (signedIn) return;
  try {
    localStorage.setItem(HKEY, serialized);
  } catch (e) {
    // QuotaExceededError or similar — fall back to keeping only last 4 turns
    try {
      localStorage.setItem(HKEY, _serialize(clipped.slice(-4)));
    } catch {
      writeSetting(HKEY, null);
    }
  }
}
function clearHistory() {
  if (confirm('Очистить диалог и результаты? Подборки и ручные отметки сохранятся.')) {
    activeRequest?.abort();
    transcript = [];
    if (!signedIn) writeSetting(HKEY, null);
    notebook.clear();
    log.innerHTML = '';
    document.getElementById('suggestions').classList.remove('force-show');
    renderSuggestions();
  }
}
// Sprint 18 — manual toggle so user can re-show example chips after the
// CSS-driven auto-hide kicks in. Force-show wins over the
// `#log:not(:empty) ~ #suggestions { display:none }` rule. Also
// re-renders chips if the container was emptied by renderSuggestions
// (history-non-empty branch — chips need re-creating).
function toggleHints() {
  const host = document.getElementById('suggestions');
  if (host.classList.contains('force-show')) {
    host.classList.remove('force-show');
    return;
  }
  if (host.children.length === 0) {
    // Re-populate; render uses history-empty shortcut so bypass it
    const saved = window._forceRender || false;
    window._forceRender = true;
    renderSuggestions();
    window._forceRender = saved;
  }
  host.classList.add('force-show');
}

function addTrace(container, result, intent) {
  const calls = result.tool_calls || [];
  if (!calls.length && !intent) return;
  const det = document.createElement('details');
  det.className = 'trace';
  const title = document.createElement('summary');
  title.textContent = 'Как получен ответ' +
    (Number.isFinite(result.elapsed_sec) ? ' · ' + String(result.elapsed_sec).replace('.', ',') + ' с' : '');
  const meta = document.createElement('div');
  meta.className = 'meta-row';
  meta.textContent = [intent, 'Вызовов ' + calls.length, 'Итераций ' + (result.iterations ?? '—')].filter(Boolean).join(' · ');
  det.append(title, meta);
  if (calls.length) {
    const pre = document.createElement('pre');
    pre.textContent = calls.map(tc =>
      '· ' + tc.name + '(' + JSON.stringify(tc.args || {}) + ')\n  → ' +
      (tc.ok === false ? 'Шаг не выполнен' : tc.result_summary || 'Готово')
    ).join('\n\n');
    det.appendChild(pre);
  }
  container.appendChild(det);
}

// Shared by a fresh answer and one restored from the notebook. `report` is
// the feedback payload. Fields that were not saved stay null.
function answerActions(badges, report) {
  const copyBtn = document.createElement('button');
  copyBtn.className = 'copy-btn'; copyBtn.type = 'button';
  copyBtn.textContent = 'Копировать';
  copyBtn.onclick = async () => {
    try {
      await navigator.clipboard.writeText(report.answer);
      copyBtn.textContent = 'Скопировано';
    } catch {
      copyBtn.textContent = 'Не удалось скопировать';
    }
    setTimeout(() => copyBtn.textContent = 'Копировать', 1600);
  };
  badges.appendChild(copyBtn);

  // Sprint 22+ — flags this assistant turn to /api/flag_bad_answer with an
  // optional user note. Admin reviews at /admin/bad_answers.
  const flagBtn = document.createElement('button');
  flagBtn.className = 'flag-btn'; flagBtn.type = 'button';
  flagBtn.textContent = 'Сообщить об ошибке';
  flagBtn.title = 'Отправить вопрос и ответ администратору для проверки';
  flagBtn.onclick = async () => {
    const note = window.prompt(
        'Администратор получит вопрос, ответ и детали запроса. При желании добавьте комментарий.',
        '');
    if (note === null) return;  // user cancelled
    flagBtn.disabled = true;
    flagBtn.textContent = '⏳ отправляю...';
    try {
      const r = await fetch('/api/flag_bad_answer', {
        method: 'POST',
        signal: WCAccount.signal,
        headers: {'Content-Type': 'application/json', ...WCAccount.authHeaders()},
        body: JSON.stringify({...report, user_note: note}),
      });
      WCAccount.check(r);
      if (r.ok) {
        const body = await r.json().catch(() => ({}));
        flagBtn.textContent = '✓ записано (' + (body.id || 'ok') + ')';
        flagBtn.classList.add('flag-btn-sent');
      } else {
        flagBtn.textContent = '✗ ошибка ' + r.status;
        flagBtn.disabled = false;
      }
    } catch (err) {
      flagBtn.textContent = '✗ сеть';
      flagBtn.disabled = false;
    }
  };
  badges.appendChild(flagBtn);
}

// The step log is not part of a saved result. Show what the record does hold
// and say that the rest is gone, instead of dropping the section.
function addSavedTrace(container, item) {
  const det = document.createElement('details');
  det.className = 'trace';
  const title = document.createElement('summary');
  title.textContent = 'Как получен ответ';
  const meta = document.createElement('div');
  meta.className = 'meta-row';
  const sources = [...new Set((item?.tables || []).map(t => t.tool))];
  meta.textContent = [item?.intent, sources.length ? 'Источники · ' + sources.join(', ') : ''].filter(Boolean).join(' · ');
  const note = document.createElement('div');
  note.className = 'meta-row';
  note.textContent = 'Подробный ход расчёта не сохраняется после обновления страницы.' +
    (sources.length ? ' Исходные таблицы открываются через «Ответ».' : '');
  if (meta.textContent) det.append(title, meta, note);
  else det.append(title, note);
  container.appendChild(det);
}

function restoreAnswer(question, message, item) {
  const div = render('assistant', message.content, null, message.partial);
  const badges = document.createElement('div');
  badges.className = 'badges';
  answerActions(badges, {question, answer: message.content, intent: item?.intent ?? null,
    intent_confidence: null, tool_calls: [], elapsed_sec: null, render_meta: null,
    critic_summary: null, history: []});
  div.appendChild(badges);
  addSavedTrace(div, item);
}

function render(role, text, extras, partial = false) {
  const div = document.createElement('div');
  div.className = 'msg ' + role;
  if (role === 'assistant') {
    renderAnswer(div, text);
    if (partial) {
      div.classList.add('partial');
      const note = document.createElement('div');
      note.className = 'partial-note';
      note.textContent = 'Ответ частичный. Часть дополнительных данных недоступна.';
      div.prepend(note);
    }
    if (extras) addTrace(div, extras, extras.intent);
  } else {
    div.textContent = text;
  }
  log.appendChild(div);
  log.scrollTop = log.scrollHeight;
  return div;
}

function renderError(msg, retryText, context, payload) {
  const div = document.createElement('div');
  div.className = 'msg error';
  const txt = document.createElement('div');
  txt.textContent = msg;
  div.appendChild(txt);
  // v2.5 demo polish: errors get a retry button. Same query, fresh request.
  if (context?.action === "reader") {
    txt.textContent += " Откройте профиль и запросите подборку заново с текущими настройками.";
  } else if (retryText) {
    const retry = document.createElement('button');
    retry.className = 'retry-scope';
    retry.type = 'button';
    retry.textContent = '↻ повторить';
    retry.onclick = () => {
      if (context.source && !notebook.get().items.some(item => item.id === context.source.id)) {
        txt.textContent = 'Исходный результат удалён. Выберите слова заново.';
        retry.remove();
        return;
      }
      submit(retryText, context, payload);
    };
    div.appendChild(retry);
  }
  log.appendChild(div);
  log.scrollTop = log.scrollHeight;
}

async function submit(text, context = notebook.context(text), payload) {
  if (send.disabled || WCAccount.signal.aborted) return;
  hideSuggestionsOnSubmit();
  const history = loadHistory();
  // A retry replays the original branch, even after other successful turns.
  // Append its new answer to the current transcript without rolling it back.
  payload ??= chatPayload(text, history, context);
  history.push({role: 'user', content: text});
  render('user', text);

  send.disabled = true;
  workspace.busy(true);
  send.textContent = '…';
  cancel.hidden = false;
  const request = new AbortController();
  activeRequest = request;
  let timedOut = false;
  const timeout = setTimeout(() => { timedOut = true; request.abort(); }, 180000);
  let reader;

  // create a live-status block we update as SSE events arrive
  const live = document.createElement('div');
  live.className = 'msg assistant';
  const status = document.createElement('div');
  status.className = 'live-status';
  status.innerHTML = '<div class=think role=status>Составляю план</div><details class=trace><summary>Ход запроса</summary><div class=plan></div><div class=steps></div></details>';
  const stepsLog = status.querySelector('.steps');
  live.appendChild(status);
  log.appendChild(live);
  log.scrollTop = log.scrollHeight;

  const t0 = Date.now();
  let phase = 'Составляю план', total = 0, skipped = 0, incomplete = false;
  const update = () => {
    status.querySelector('.think').textContent = phase + ' · ' + Math.floor((Date.now()-t0)/1000) + ' с';
  };
  const timer = setInterval(update, 1000);
  const toolRows = new Map();
  const tools = [];
  let intentLabel = null;        // captured from {event:'intent'} early in stream
  let intentConfidence = null;   // confidence value from same event
  let criticInfo  = null;        // captured from {event:'critic'} late in stream

  try {
    const r = await fetch('/api/chat/stream', {
      method: 'POST',
      headers: {'Content-Type': 'application/json', ...WCAccount.authHeaders()},
      body: payload,
      signal: request.signal,
    });
    WCAccount.check(r);
    if (!r.ok || !r.body) throw new Error('HTTP ' + r.status);
    reader = r.body.getReader();
    const decoder = new TextDecoder('utf-8', {fatal: true});
    let buffer = '';
    let answerText = '';
    let final, streamError;

    while (!final) {
      const {done, value} = await reader.read();
      request.signal.throwIfAborted();
      if (done) break;
      buffer = (buffer + decoder.decode(value, {stream:true})).replace(/\r\n/g, '\n');
      // SSE messages: lines of "data: <json>\n\n"
      let idx;
      while ((idx = buffer.indexOf('\n\n')) !== -1) {
        const raw = buffer.slice(0, idx); buffer = buffer.slice(idx+2);
        if (raw.startsWith(':')) continue;
        if (!raw.startsWith('data:')) throw new Error('Invalid event');
        const ev = JSON.parse(raw.slice(5));
        if (!ev || typeof ev.event !== 'string') throw new Error('Invalid event');
        switch (ev.event) {
          case 'plan':
          case 'v4_plan': {
            const steps = Array.isArray(ev.steps) ? ev.steps : [];
            total = ev.total || steps.length;
            const names = [...new Set(steps.map(s => s.tool))];
            status.querySelector('.plan').textContent = 'План · шагов ' + total + ' · ' + names.join(' → ');
            phase = 'Начинаю поиск';
            break;
          }
          case 'tool_skip':
            skipped++;
            phase = 'Шаг пропущен';
            break;
          case 'budget_exceeded':
            streamError = true;
            phase = 'Достигнут лимит, собираю доступные данные';
            break;
          case 'iter': {
            const row = document.createElement('div');
            row.className = 'iter';
            row.textContent = '— Итерация ' + ev.n + ' —';
            stepsLog.appendChild(row);
            break;
          }
          case 'tool_call': {
            total = ev.total || total;
            const n = (ev.step_idx ?? (tools.length + skipped)) + 1;
            const subject = ev.args?.word ?? ev.args?.lemma ?? ev.args?.pg_id;
            phase = 'Шаг ' + n + (total ? ' из ' + total : '') +
              (subject ? ' · ' + String(subject).slice(0, 80) : '');
            const row = document.createElement('div');
            row.className = 'row run';
            row.innerHTML = '<span class=ico></span><b></b><span class=args></span>';
            row.querySelector('b').textContent = ev.name;
            row.querySelector('.args').textContent =
              ' ' + JSON.stringify(ev.args || {}).slice(0, 80);
            stepsLog.appendChild(row);
            toolRows.set(ev.name, row);
            tools.push({name: ev.name, args: ev.args});
            break;
          }
          case 'tool_result': {
            const row = toolRows.get(ev.name);
            incomplete ||= ev.ok !== true;
            phase = ev.ok === true ? 'Обрабатываю данные' : 'Шаг не выполнен';
            if (row) {
              row.classList.remove('run');
              row.classList.add(ev.ok === true ? 'ok' : 'fail');
              toolRows.delete(ev.name);
              const ms = document.createElement('span'); ms.className = 'ms';
              ms.textContent = ev.ms + ' мс';
              row.appendChild(ms);
            }
            if (tools.length) tools[tools.length-1].result_summary = ev.summary;
            break;
          }
          case 'intent':
            intentLabel = ev.label;
            intentConfidence = ev.confidence;
            phase = 'Составляю план';
            break;
          case 'critic':
            criticInfo = ev;
            phase = 'Завершаю проверку';
            break;
          case 'answer':
            answerText = ev.text;
            break;
          case 'done':
            final = ev;
            if ((ev.stop_reason && ev.stop_reason !== 'complete') || toolRows.size) streamError = true;
            incomplete ||= ev.partial === true || (Array.isArray(ev.tool_calls) && ev.tool_calls.some(t => t.ok === false));
            break;
          case 'error':
            streamError = true;
            break;
        }
        update();
        stepsLog.scrollTop = stepsLog.scrollHeight;
        log.scrollTop = log.scrollHeight;
        if (final) break;
      }
    }

    if (final?.stop_reason === 'max_iterations' && (typeof answerText !== 'string' || !answerText.trim())) {
      live.remove();
      renderError('Достигнут лимит времени или шагов. Попробуйте сузить запрос.', text, context, payload);
      return;
    }
    if (!final || typeof answerText !== 'string' || !answerText.trim()) {
      throw new Error('Missing final answer');
    }
    // upgrade the live block to the proper assistant bubble
    clearInterval(timer);
    renderAnswer(live, answerText);
    if (streamError || incomplete) {
      live.classList.add('partial');
      const warning = document.createElement('div');
      warning.className = 'partial-note';
      warning.setAttribute('role', 'status');
      warning.textContent = final.stop_reason === 'max_iterations'
        ? 'Ответ неполный. Достигнут лимит времени или шагов.'
        : streamError ? 'Ответ неполный. Не удалось завершить запрос.'
        : 'Ответ частичный. Часть дополнительных данных недоступна.';
      live.prepend(warning);
    }

    const badges = document.createElement('div');
    badges.className = 'badges';
    if (criticInfo && !streamError && !incomplete) {
      const b = document.createElement('span');
      const clean = criticInfo.status === 'checked' && criticInfo.verified === true && !criticInfo.issues_flagged;
      const exact = criticInfo.source === 'evidence';
      b.className = 'badge critic ' + (clean && !criticInfo.issues_flagged ? 'ok' : 'warn');
      b.title = criticInfo.summary || '';
      b.textContent = criticInfo.issues_flagged ? '⚠ Есть замечания'
        : clean ? '✓ Проверено'
        : criticInfo.status === 'checked' ? 'Ответ не подтверждён'
        : criticInfo.status === 'unavailable' ? 'Проверка недоступна'
        : criticInfo.status === 'inconclusive' ? 'Проверка не дала однозначного результата'
        : criticInfo.source === 'estimate' ? 'Оценка модели'
        : exact ? (intentLabel === 'word_usage_reference' || intentLabel === 'research_common' ? 'Оценка wordfreq' : 'Таблица из данных корпуса')
        : 'Без дополнительной проверки';
      badges.appendChild(b);
    }
    answerActions(badges, {
      question: text,
      answer: answerText,
      intent: intentLabel,
      intent_confidence: intentConfidence,
      tool_calls: final.tool_calls || tools,
      elapsed_sec: final.elapsed_sec,
      render_meta: final.render_meta || null,
      critic_summary: criticInfo ? criticInfo.summary : null,
      history: [...JSON.parse(payload).history, {role:'user', content:text}].slice(-10),
    });
    live.appendChild(badges);

    // Sprint 11.5: retry-with-scope on clarify. Pre-fill the textarea with
    // the last user question so Stan can append the missing scope (author,
    // book, period) and re-send without retyping. Cheap UX win — clarify
    // answers happen ~3-4/40 in the bench, and retyping the long Q40
    // pasted from the vault is annoying.
    if (intentLabel === 'clarify') {
      const retryBtn = document.createElement('button');
      retryBtn.className = 'retry-scope'; retryBtn.type = 'button';
      retryBtn.textContent = '↻ уточнить и переспросить';
      retryBtn.onclick = () => {
        q.value = text;
        q.focus();
        q.setSelectionRange(text.length, text.length);
      };
      live.appendChild(retryBtn);
      // v2.8: count consecutive clarifies; show help overlay after 3.
      bumpClarify();
    } else {
      // Successful response — reset the clarify streak counter.
      resetClarifyStreak();
    }

    if (request.signal.aborted || !live.isConnected) return;
    addTrace(live, final, intentLabel);
    if (!streamError) {
      if (!incomplete && final.research) notebook.commit(final.research, text, answerText);
      history.push({role: 'assistant', content: answerText, partial: incomplete});
      saveHistory(history);
    } else {
      renderError('Ответ неполный и не добавлен в историю.', text, context, payload);
    }
    log.scrollTop = log.scrollHeight;
    if (stats.open) refreshStats();
  } catch {
    const visible = live.isConnected;
    live.remove();
    if (visible) renderError(timedOut ? 'Истекло время ожидания.'
      : request.signal.aborted ? 'Запрос отменён.' : 'Ответ прерван.', text, context, payload);
  } finally {
    clearInterval(timer);
    clearTimeout(timeout);
    if (reader) {
      reader.cancel().catch(() => {});
      reader.releaseLock();
    }
    activeRequest = null;
    cancel.hidden = true;
    send.disabled = false;
    if (!WCAccount.signal.aborted) workspace.busy(false);
    send.textContent = 'Отправить';
    q.focus();
  }
}

// v2.5 demo polish: render clickable suggestion chips so a first-time
// user sees what they CAN ask, not «здесь была подсказка тонким серым».
// Hidden as soon as the conversation starts (first message in log).
const SUGGESTIONS = [
  { cat: 'Стиль автора', items: [
    'фирменные слова Оскара Уайльда',
    'сравни По и Лавкрафта по стилю',
    'на кого по стилю похож Doyle',
  ]},
  { cat: 'Книги', items: [
    'уровень сложности Pride and Prejudice',
    'архаизмы в Dracula',
    'характерные прилагательные в "The Picture of Dorian Gray"',
  ]},
  { cat: 'Слова', items: [
    'этимология слова sword',
    'что соседствует со словом fog у викторианцев',
    'примеры использования слова "ajar"',
  ]},
  { cat: 'Корпус', items: [
    'сколько книг в базе',
    'что у тебя с копирайтом',
    'топ-5 британских авторов по скачиваниям',
  ]},
];
function renderSuggestions() {
  const host = document.getElementById('suggestions');
  // Sprint 18 — force-show bypasses the «empty when history non-empty»
  // guard, so the manual «💡 примеры» button can repopulate chips.
  if (!window._forceRender && loadHistory().length > 0) {
    host.innerHTML = ''; return;
  }
  host.innerHTML = '';
  for (const group of SUGGESTIONS) {
    const wrapper = document.createElement('div');
    wrapper.style.cssText = 'width:100%; display:flex; flex-wrap:wrap; gap:8px; align-items:baseline;';
    const h = document.createElement('h3'); h.textContent = group.cat;
    wrapper.appendChild(h);
    for (const item of group.items) {
      const chip = document.createElement('span');
      chip.className = 'chip';
      chip.textContent = item;
      chip.onclick = () => {
        q.value = item;
        q.focus();
        document.getElementById('f').requestSubmit();
      };
      wrapper.appendChild(chip);
    }
    host.appendChild(wrapper);
  }
}
function hideSuggestionsOnSubmit() {
  // v2.8 — keep chips visible but collapse them so they don't crowd the
  // log. Click on the «💡 примеры запросов» label to expand again.
  const host = document.getElementById('suggestions');
  if (!host.classList.contains('collapsed') && host.children.length > 0) {
    host.classList.add('collapsed');
    host.onclick = (ev) => {
      // Only toggle when clicking the empty label area, not a chip
      if (ev.target === host) {
        host.classList.toggle('collapsed');
      }
    };
  }
}

// v2.8: progressive help overlay after N consecutive clarify responses.
const CLARIFY_KEY = 'wordcracker_clarify_streak';
function bumpClarify() {
  const n = (parseInt(readSetting(CLARIFY_KEY) || '0', 10) + 1);
  writeSetting(CLARIFY_KEY, String(n));
  if (n >= 3) {
    document.getElementById('help-overlay').style.display = 'block';
  }
}
function resetClarifyStreak() {
  writeSetting(CLARIFY_KEY, '0');
  document.getElementById('help-overlay').style.display = 'none';
}
function dismissHelp() {
  document.getElementById('help-overlay').style.display = 'none';
  writeSetting(CLARIFY_KEY, '0');
}
function useExample(text) {
  dismissHelp();
  q.value = text;
  document.getElementById('f').requestSubmit();
}

// Load service diagnostics only when the version disclosure is open.
const stats = document.getElementById('service-info');
stats.querySelector('summary').textContent = stats.querySelector('.stat-val').textContent.split(' · ')[0];
document.addEventListener('click', e => { if (!stats.contains(e.target)) stats.open = false; }, {signal:WCAccount.signal});
document.addEventListener('keydown', e => { if (e.key === 'Escape') stats.open = false; }, {signal:WCAccount.signal});
stats.addEventListener('toggle', () => { if (stats.open) refreshStats(); });
async function refreshStats() {
  try {
    const r = await fetch('/api/stats', {cache: 'no-store', signal: WCAccount.signal});
    if (!r.ok) return;
    const s = await r.json();
    const total = s.total || 0;
    document.getElementById('stat-total').textContent = total;
    if (total > 0) {
      const avgMs = s.avg_elapsed_ms || 0;
      document.getElementById('stat-avg').textContent = (avgMs / 1000).toFixed(1) + 's';
      const cacheRate = s.cache_hit_rate || 0;
      document.getElementById('stat-cache').textContent =
        (cacheRate * 100).toFixed(0) + '% (' + (s.cache_hits || 0) + '/' + (s.cache_calls || 0) + ')';
      const cflag = s.critic_flagged || 0;
      const cel = document.getElementById('stat-critic');
      cel.textContent = cflag + '/' + total;
      cel.className = cflag > total * 0.3 ? 'stat-warn' : 'stat-val';
    } else {
      document.getElementById('stat-avg').textContent = '—';
      document.getElementById('stat-cache').textContent = '—';
      document.getElementById('stat-critic').textContent = '—';
    }
  } catch (e) { /* silent */ }
}
WCAccount.signal.addEventListener('abort', () => {
  activeRequest?.abort();
  transcript = [];
  q.value = '';
  log.replaceChildren();
  workspace.destroy();
}, {once:true});

// v2.5 onboarding: show first-visit splash. Suppress on returning users
// (localStorage flag set on dismiss).
const ONB_KEY = 'wordcracker_onboarded_v1';
function dismissOnboarding() {
  document.getElementById('onboarding-overlay').style.display = 'none';
  writeSetting(ONB_KEY, '1');
  q.focus();
}
if (!readSetting(ONB_KEY) && loadHistory().length === 0) {
  document.getElementById('onboarding-overlay').style.display = 'flex';
}

// restore history
{
  const saved = [...notebook.get().items];
  let question = '';
  for (const m of loadHistory()) {
    if (m.role === 'user') {
      question = m.content;
      render('user', question);
      continue;
    }
    // Repeated questions can have identical answers. Take records in order.
    const at = saved.findIndex(i => i.question === question && i.answer_md === m.content);
    restoreAnswer(question, m, at < 0 ? null : saved.splice(at, 1)[0]);
  }
}
renderSuggestions();
// The sign-in gate keeps the chat hidden during restore. Wait for the
// first visible layout, when scrollHeight reflects the restored messages.
if (transcript.length) requestAnimationFrame(() => {
  if (log.isConnected) log.scrollTop = log.scrollHeight;
});

// v5 Phase 5 P8 — composer size cap. B-R14-17 closure: prevent oversized
// inputs from poisoning localStorage history → next normal request 400'ing.
// Counted in bytes (TextEncoder) since localStorage / SSE think in bytes.
const COMPOSER_MAX_BYTES = __COMPOSER_MAX_BYTES__;
function composerByteSize(s) {
  try { return new Blob([s]).size; } catch { return s.length; }
}
document.getElementById('f').addEventListener('submit', e => {
  e.preventDefault();
  const text = q.value.trim();
  if (!text || send.disabled) return;
  const size = composerByteSize(text);
  if (size > COMPOSER_MAX_BYTES || [...text].length > 4000) {
    const div = document.createElement('div');
    div.className = 'msg error';
    div.innerHTML = '⚠️ Запрос слишком длинный — <b>' + Math.round(size/1024) +
      ' КБ</b> при лимите ' + Math.round(COMPOSER_MAX_BYTES/1024) + ' КБ и 4000 символов. ' +
      'Большие тексты не отправляются и не пишутся в историю. ' +
      'Сократи запрос (или загрузи книгу через <code>/admin/</code> и спрашивай по PG id).';
    log.appendChild(div);
    log.scrollTop = log.scrollHeight;
    return;
  }
  q.value = '';
  submit(text);
});
q.addEventListener('keydown', e => {
  if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
    e.preventDefault();
    document.getElementById('f').requestSubmit();
  }
});
Object.assign(window, {clearHistory, toggleHints, useExample, dismissHelp, dismissOnboarding});
});
</script>
</body>
</html>
"""


def _build_version_strings() -> tuple[str, str]:
    """Render version string + tooltip for the UI header.

    Returns (display, tooltip):
      display — short string for the header pill (version + short SHA)
      tooltip — longer string with version, full SHA, build time, caps.

    ADR-B3 (S-B3): the chip now carries the runtime build identity
    (short git_sha) alongside ANALYTICS_VERSION, NOT feature-flag
    state — so an operator can confirm "the new commit is live" at
    a glance, and the value does not change when WC_* toggles flip.
    """
    try:
        from scripts.v2.__version__ import (
            ANALYTICS_VERSION as _v,
            get_git_sha,
            get_build_time,
        )
        _sha = get_git_sha()
        _build_time = get_build_time()
    except Exception:
        _v = "unknown"
        _sha = "unknown"
        _build_time = "unknown"
    _sha_short = _sha[:7] if _sha != "unknown" else "unknown"
    display = f"v{_v} · {_sha_short} · planner→router→renderer→critic"
    tooltip = (
        f"wordcracker analytics v{_v}\n"
        f"git: {_sha} · built {_build_time}\n"
        f"engine: v2 (planner → router → renderer → critic)\n"
        f"composer cap: {COMPOSER_MAX_BYTES} bytes\n"
        f"history clip: {MAX_HISTORY_TURNS} turns / {MAX_HISTORY_BYTES} bytes server-side"
    )
    return display, tooltip


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args, **kwargs):
        return

    def _send(self, code, body, ctype, cookies=()):
        body_bytes = body if isinstance(body, bytes) else body.encode("utf-8")
        try:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            for cookie in cookies:
                self.send_header("Set-Cookie", cookie)
            self.send_header("Content-Length", str(len(body_bytes)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body_bytes)
        except (BrokenPipeError, ConnectionResetError):
            pass  # client closed the connection mid-response

    def do_GET(self):
        asset = self.path.partition("?")[0]
        if asset in ("/notebook.js", "/research.js", "/research.css", "/account.js", "/account.css"):
            web = Path(__file__).resolve().parents[1] / "web"
            file = web / "public" / asset[1:]
            if not file.is_file():
                file = web / "dist" / asset[1:]
            if not file.is_file():
                return self._send(404, "", "text/plain")
            mime = "text/css" if asset.endswith(".css") else "text/javascript"
            return self._send(200, file.read_bytes(), mime + "; charset=utf-8")
        # Private moderation history must never become an account feature.
        if accounts.enabled() and asset.startswith("/admin/"):
            return self._send(404, "", "text/plain")
        if self.path == "/health":
            # ADR-B3 / D-SB3-2: /health is JSON, not plain "ok". Body
            # carries git_sha + build_time + version so
            # verify_deployed_image.sh and `curl /health | jq` can confirm
            # the running process matches the expected SHA. HTTP 200
            # semantics unchanged → compose healthcheck still works.
            from scripts.v2.__version__ import runtime_identity
            body = dict(runtime_identity())
            # S-B8: liveness is 200 (socket bound); readiness is this flag,
            # which flips true only when the background _warmup() completes.
            body["ready"] = _READY.is_set()
            return self._send(200,
                              json.dumps(body, ensure_ascii=False),
                              "application/json; charset=utf-8")
        if self.path == "/api/tools":
            tools = [{"name": t["function"]["name"],
                      "description": t["function"]["description"]} for t in TOOLS_SPEC]
            return self._send(200, json.dumps(tools, ensure_ascii=False, indent=2),
                              "application/json; charset=utf-8")
        if self.path == "/api/stats":
            # Sprint 11.5: stats footer polls this every 30s. Aggregates the
            # in-process ring buffer of the last 256 v2 requests. Empty when
            # the ring buffer is fresh after restart.
            #
            # Hardening (v2.3.2): emit ONLY the counters the footer needs.
            # `aggregate_recent()` also returns an `intents` histogram and a
            # `slow_tools` list — both useful for the status dashboard but
            # they leak user query patterns and which tools are heavy enough
            # to DoS, which is reconnaissance for an attacker who slipped
            # past nginx Basic Auth.
            try:
                from scripts.v2.observability import aggregate_recent
                full = aggregate_recent()
                payload = {
                    "total":           full.get("total", 0),
                    "avg_elapsed_ms":  full.get("avg_elapsed_ms", 0),
                    "cache_hit_rate":  full.get("cache_hit_rate", 0.0),
                    "cache_hits":      full.get("cache_hits", 0),
                    "cache_calls":     full.get("cache_calls", 0),
                    "critic_flagged":  full.get("critic_flagged", 0),
                }
            except ImportError:
                payload = {"total": 0}
            return self._send(200, json.dumps(payload, ensure_ascii=False, default=str),
                              "application/json; charset=utf-8")
        # Sprint 22+ — admin: list flagged bad answers as JSON.
        # Behind same Basic Auth as the rest. JSONL on disk so ops can
        # also grep / tail directly from the host.
        if self.path == "/admin/bad_answers" or self.path.startswith(
                "/admin/bad_answers?"):
            try:
                from scripts.v2.feedback import list_recent
            except ImportError:
                return self._send(500,
                                  json.dumps({"error": "feedback unavailable"}),
                                  "application/json")
            # Parse query string ?limit=N&days=N
            limit = 200
            days = 7
            if "?" in self.path:
                qs = self.path.split("?", 1)[1]
                from urllib.parse import parse_qs
                params = parse_qs(qs)
                try:
                    limit = max(1, min(int(params.get("limit", ["200"])[0]),
                                        1000))
                except (ValueError, IndexError):
                    pass
                try:
                    days = max(1, min(int(params.get("days", ["7"])[0]), 90))
                except (ValueError, IndexError):
                    pass
            try:
                records = list_recent(days_back=days, limit=limit)
            except Exception:
                return self._send(500,
                                  json.dumps({"error": "feedback unavailable"}),
                                  "application/json")
            return self._send(200,
                              json.dumps({"count": len(records),
                                          "records": records},
                                         ensure_ascii=False, default=str,
                                         indent=2),
                              "application/json; charset=utf-8")
        # v5 Phase 5 P8 — surface version + v5 toggles in the UI header.
        # Stan R14 TL;DR: «версия не подтверждена — `v3.2.0-alphaX` нигде
        # не выводится в UI». Now resolved at render time, with active
        # v5 pipeline flags visible as part of the tooltip.
        version_display, version_tooltip = _build_version_strings()
        page = (PAGE
                .replace("__ASSISTANT_NAME__", ASSISTANT_NAME)
                .replace("__VERSION_DISPLAY__", version_display)
                .replace("__VERSION_TOOLTIP__", version_tooltip)
                .replace("__COMPOSER_MAX_BYTES__", str(COMPOSER_MAX_BYTES)))
        return self._send(200, page, "text/html; charset=utf-8")

    def _stream_chat(self, payload):
        """SSE endpoint — pump ask_stream events to the client."""
        question, history, err = self._sanitize_chat_payload(payload)
        if err:
            return self._send(400, json.dumps({"error": err}), "application/json")
        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Accel-Buffering", "no")  # disable nginx buffering
            self.end_headers()
        except (BrokenPipeError, ConnectionResetError):
            return  # client already gone before we wrote a byte

        # Sprint 22+ alpha6 (Round 13 B1) — SSE keep-alive heartbeat.
        # Long tool calls (~60-120s for heavy queries) used to silently
        # drop the connection because no event fired during the wait,
        # and nginx/CF closed the idle stream. Wrap the generator in
        # a queue+thread: a short heartbeat also detects disconnect
        # during a long tool call. The main loop writes an
        # SSE comment `:keepalive\n\n` on timeout. Comments don't
        # trigger client `onmessage` so the UI stays clean.
        import queue, threading
        from scripts.api_loop import final_status, public_event
        ev_q: queue.Queue = queue.Queue()
        SENTINEL = object()
        # S-P2b — set on client disconnect so the producer thread closes
        # the Ollama socket and the single runner slot frees (~2.7s)
        # instead of finishing an orphaned 60-120s generation.
        cancel_event = threading.Event()

        def _producer():
            try:
                for ev in ask_stream(question, history=history,
                                     cancel_event=cancel_event,
                                     **({"research": payload["research"]} if "research" in payload else {})):
                    ev_q.put(ev)
            except Exception as e:
                ev_q.put({"_producer_error": e})
            finally:
                ev_q.put(SENTINEL)

        threading.Thread(target=_producer, daemon=True).start()

        saw_answer = False
        failed = False
        optional_miss = False
        pending = 0
        budget_exceeded = False
        try:
            while True:
                try:
                    ev = ev_q.get(timeout=2)
                except queue.Empty:
                    # Keep connection alive while a tool runs > 20s.
                    try:
                        self.wfile.write(b": keepalive\n\n")
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError):
                        cancel_event.set()  # S-P2b — free the runner slot
                        return
                    except Exception:
                        cancel_event.set()
                        return
                    continue
                if ev is SENTINEL:
                    raise EOFError("pipeline ended without done")
                if isinstance(ev, dict) and "_producer_error" in ev:
                    raise ev["_producer_error"]
                kind = ev.get("event")
                if kind in ("thinking", "reasoning", "reasoning_content", "render_token"):
                    continue
                ev = public_event(ev)
                if kind == "answer":
                    saw_answer = isinstance(ev.get("text"), str) and bool(ev["text"].strip())
                elif kind == "error":
                    failed = True
                    ev = {"event": "error", "kind": "pipeline",
                          "message": "Не удалось завершить запрос."}
                elif kind == "budget_exceeded":
                    budget_exceeded = True
                elif kind == "tool_call":
                    pending += 1
                elif kind == "tool_result":
                    pending = max(0, pending - 1)
                    if ev.get("ok") is not True:
                        if ev.get("optional") is True:
                            optional_miss = True
                        else:
                            failed = True
                elif kind == "done":
                    ev.update(final_status(ev, budget=budget_exceeded,
                                           failed=failed or pending or not saw_answer,
                                           optional_miss=optional_miss))
                line = "data: " + public_json(ev) + "\n\n"
                try:
                    self.wfile.write(line.encode("utf-8"))
                    self.wfile.flush()
                    if kind == "done":
                        return
                except (BrokenPipeError, ConnectionResetError):
                    cancel_event.set()  # S-P2b — signal producer to close socket
                    return  # client gone — stop pumping events
                except Exception:
                    cancel_event.set()
                    return  # client gone (TLS error, etc.)
        except Exception:
            cancel_event.set()
            # Headers are already sent. End with an explicit failure, never
            # an answer-shaped fallback that a client might add to history.
            payload = "data: " + json.dumps({
                "event": "error", "kind": "server",
                "message": "Сбой сервера. Попробуй ещё раз через минуту.",
            }, ensure_ascii=False) + "\n\n"
            try:
                self.wfile.write(payload.encode("utf-8"))
                self.wfile.write(b'data: {"event":"done","stop_reason":"tool_error","partial":true}\n\n')
                self.wfile.flush()
            except Exception:
                pass

    def _read_payload_capped(self) -> tuple[dict, str | None]:
        """Read POST body with a hard cap and return parsed JSON or an error.

        Caps:
          * Content-Length ≤ MAX_PAYLOAD_BYTES (64 KB) — normal chat payloads
            are < 1 KB; 64 KB tolerates a hand-pasted Q40 with a 100-item
            history. Anything larger is almost certainly an attempt to DoS
            the LLM or the JSON parser with a giant blob.
          * Body is read in one shot from rfile but capped, so we never burn
            unbounded memory on a malicious Content-Length: 1000000000 header.
        """
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except (TypeError, ValueError):
            return {}, "bad content-length"
        if length > MAX_PAYLOAD_BYTES:
            return {}, (f"payload too large ({length} > {MAX_PAYLOAD_BYTES} bytes); "
                        f"trim history or split into multiple queries")
        if length < 0:
            return {}, "negative content-length"
        raw = self.rfile.read(min(length, MAX_PAYLOAD_BYTES))
        try:
            payload = json.loads(raw or b"{}")
        except (ValueError, UnicodeError, RecursionError):
            return {}, "bad json"
        if not isinstance(payload, dict):
            return {}, "payload must be a JSON object"
        return payload, None

    def _sanitize_chat_payload(self, payload: dict) -> tuple[str, list, str | None]:
        """Validate + clip question/history. Returns (question, history, err)."""
        if not isinstance(payload, dict) or not isinstance(payload.get("question", ""), str):
            return "", [], "question must be a string"
        question = clean_text(payload.get("question"))
        if not question:
            return "", [], "empty question"
        if len(question) > MAX_QUESTION_CHARS:
            return "", [], (f"question too long ({len(question)} > "
                            f"{MAX_QUESTION_CHARS} chars); split into smaller asks")
        if "research" in payload:
            from scripts.v2.planner.research import validate
            try:
                validate(payload["research"])
            except ValueError:
                return "", [], "invalid research context"
        return question, clean_history(payload.get("history")), None

    def do_POST(self):
        if self.path.startswith("/api/account/"):
            operation = self.path[len("/api/account/"):]
            limit = accounts.MAX_STATE + 256 if operation == "notebook" else 24576
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                return self._send(400, "{}", "application/json")
            if not 0 < length <= limit:
                return self._send(413, "{}", "application/json")
            status, data, cookies = accounts.handle(operation, self.headers, self.rfile.read(length))
            return self._send(status, public_json(data), "application/json; charset=utf-8", cookies)
        status = accounts.authorize(self.headers) if accounts.enabled() else 200
        if status != 200:
            return self._send(status, "{}", "application/json")
        # S-B8: reject real chat traffic until warmup completes. nginx
        # proxy_pass to :8890 has no health gating, so now that the socket
        # binds BEFORE warmup it would otherwise forward requests into a
        # cold/racing runtime. A 503 preserves the old "no cold requests during
        # warmup" guarantee (previously enforced by connection-refused) and
        # avoids racing the warmup thread's model loads. Liveness/diagnostic
        # GETs (/health, /api/tools, /api/stats) stay up. /api/flag_bad_answer
        # needs no models, so it is not gated.
        if (self.path == "/api/chat/stream"
                or self.path == "/api/chat"
                or self.path.startswith("/api/chat?")) and not _READY.is_set():
            return self._send(503,
                              json.dumps({"error": "warming up — model load in "
                                                   "progress, retry shortly",
                                          "ready": False}, ensure_ascii=False),
                              "application/json; charset=utf-8")
        if self.path == "/api/chat/stream":
            payload, err = self._read_payload_capped()
            if err:
                return self._send(400, json.dumps({"error": err}).encode("utf-8"),
                                  "application/json")
            return self._stream_chat(payload)
        # Sprint 22+ — user feedback collection. Stan asked for a way
        # to flag bad answers from the chat UI so fixes can be
        # prioritized from real user reports instead of waiting for
        # external Claude rounds. Append-only JSONL at
        # /workspace/spgc/derived/v2_feedback/bad-YYYY-MM-DD.jsonl.
        if self.path == "/api/flag_bad_answer":
            payload, err = self._read_payload_capped()
            if err:
                return self._send(400, json.dumps({"error": err}).encode("utf-8"),
                                  "application/json")
            try:
                from scripts.v2.feedback import record_bad_answer
            except ImportError:
                return self._send(500,
                                  json.dumps({"error": "feedback unavailable"}),
                                  "application/json")
            try:
                ip = (self.headers.get("X-Forwarded-For")
                      or self.client_address[0])
                rec = record_bad_answer(
                    question=payload.get("question") or "",
                    answer=payload.get("answer") or "",
                    intent=payload.get("intent"),
                    intent_confidence=payload.get("intent_confidence"),
                    tool_calls=payload.get("tool_calls") or [],
                    elapsed_sec=payload.get("elapsed_sec"),
                    render_meta=payload.get("render_meta"),
                    critic_summary=payload.get("critic_summary"),
                    user_note=payload.get("user_note"),
                    history=payload.get("history") or [],
                    ip=ip,
                )
            except ValueError:
                return self._send(400,
                                  json.dumps({"error": "invalid feedback"}),
                                  "application/json")
            except Exception:
                return self._send(500,
                                  json.dumps({"error": "feedback unavailable"}),
                                  "application/json")
            return self._send(200,
                              json.dumps({"ok": True, "id": rec["id"]},
                                         ensure_ascii=False),
                              "application/json; charset=utf-8")
        if not (self.path == "/api/chat" or self.path.startswith("/api/chat?")):
            return self._send(404, b"not found", "text/plain")
        payload, err = self._read_payload_capped()
        if err:
            return self._send(400, json.dumps({"error": err}).encode("utf-8"),
                              "application/json")
        question, history, err = self._sanitize_chat_payload(payload)
        if err:
            return self._send(400, json.dumps({"error": err}).encode("utf-8"),
                              "application/json")
        t0 = time.time()
        try:
            from scripts.api_loop import final_status, public_event
            res = public_event(ask(question, history=history,
                                   **({"research": payload["research"]} if "research" in payload else {})))
            res = {**res, **final_status(
                res, failed=not isinstance(res.get("answer"), str) or not res["answer"].strip(),
                optional_miss=any(t.get("ok") is False for t in res.get("tool_calls", [])))}
        except Exception:
            return self._send(500, json.dumps({"error": "request failed"}),
                              "application/json")
        print(f"[chat:v2] {res['iterations']} iter, "
              f"{len(res['tool_calls'])} call(s), {res['elapsed_sec']}s "
              f"(wall {time.time()-t0:.1f}s)", file=sys.stderr)
        return self._send(200, public_json(res),
                          "application/json; charset=utf-8")


def _warmup():
    """Pre-load ChromaDB + SentenceTransformer on cuda so the first user
    query that hits semantic_search or word_contexts_global doesn't pay the
    30+ second cold-load cost. Logs timing but never crashes the server —
    if warmup fails (e.g. chromadb file is being rebuilt), the tools will
    just take their first call slow path as they did before."""
    import sys as _sys, time as _time
    try:
        from scripts.v2.search_startup import warm_index
        t = _time.perf_counter()
        warm_index()
        print(f"[chat] chromadb+embedder warmed in {_time.perf_counter()-t:.1f}s",
              file=_sys.stderr, flush=True)
    except Exception as e:
        print(f"[chat] warmup failed (non-fatal): {type(e).__name__}: {e}",
              file=_sys.stderr, flush=True)
    # S-P2c (#4): the v2 dispatch meta-query warming (corpus_overview,
    # top_authors_by x3, author_metadata) was pure result-CACHE warming — no
    # model load — i.e. the dead-weight довесок. CUT: it only pre-filled
    # parquet/result caches the deploy probe never measures, at startup cost.
    # The load-bearing model warms (chroma+embedder above, BGE below, spaCy +
    # ollama below) are what /health.ready actually gates on (S-B8 ADR).
    # S-R5 coldstart P11 (2026-05-31) — warm the BGE cross-encoder reranker.
    # The chromadb+embedder warm above covers hybrid_search's BI-encoder,
    # but find_book_by_topic's planner path (book_similar / «что почитать
    # после X») reranks with BAAI/bge-reranker-base, which lazy-loads
    # (~440 MB → RAM + torch init) on its FIRST compute(). The model is
    # baked into the image (Dockerfile), so this is a disk-load, not a
    # download — a few seconds, well inside the 60s /health wait budget
    # (predeploy_probe_suite.wait_for_health). _warmup runs BEFORE
    # serve_forever, so loading here means the deploy probe's first
    # find_book_by_topic call sees the reranker warm instead of paying the
    # cold load inside the request — P11 was 128s cold (latency_under_s=60
    # → FAIL) vs 7.7s warm. One tiny representative pair forces _load() +
    # predict (warms torch kernels too) without depending on corpus hits.
    try:
        from scripts.v2.search_startup import warm_reranker
        t = _time.perf_counter()
        warm_reranker()
        print(f"[chat] BGE reranker warmed in {_time.perf_counter()-t:.1f}s",
              file=_sys.stderr, flush=True)
    except Exception as e:
        print(f"[chat] BGE reranker warmup failed (non-fatal): "
              f"{type(e).__name__}: {e}", file=_sys.stderr, flush=True)
    # S-P2c (#4) — MODEL-ONLY readiness touches for the P7/P8 tool paths.
    # The S-R5 fix warmed these paths by dispatching the FULL tools
    # (learning_words / hybrid_search / enrich_word / word_etymology), which
    # ALSO computed+cached a result — that compute is the cuttable dead-weight.
    # Per the S-B8 ADR the *model loads* ARE the /health.ready definition and
    # must stay, so here we load ONLY the models the probes pay cold, WITHOUT
    # computing any tool result:
    #   • spaCy en_core_web_sm — the model P8 (learning_words lemmatizer/POS)
    #     and P7 (word POS) cold-load on first use; warming the model dir into
    #     page cache + the spaCy import is the load-bearing part.
    #   • ollama wordcracker:v2 — P7 enrich_word does an /api/generate round
    #     trip; a 1-token generate at the SAME num_ctx (get_model_ctx) +
    #     keep_alive=-1 loads the runner into VRAM so the first real enrich
    #     neither cold-loads NOR rebuilds on a ctx flip (S-P2 num_ctx thrash).
    # chroma+embedder (P7 hybrid_search BI-encoder) and BGE rerank are loaded
    # in the blocks above and stay. FTS5 (sqlite) is not a model — its first
    # query is sub-second off the page cache. Acceptance guard: cold-gate must
    # stay 12/12 after this trim; if P7/P8 regress, a model-only touch missed
    # its path (and warmup-timing logs confirm the cache-dispatches are gone).
    try:
        import spacy
        t = _time.perf_counter()
        spacy.load("en_core_web_sm")
        print(f"[chat] spaCy en_core_web_sm warmed in {_time.perf_counter()-t:.1f}s "
              f"(model-only load, no tool result)",
              file=_sys.stderr, flush=True)
    except Exception as e:
        print(f"[chat] spaCy warmup failed (non-fatal): "
              f"{type(e).__name__}: {e}", file=_sys.stderr, flush=True)
    try:
        import os as _os, requests as _requests
        from scripts.v2.token_budget import get_model_ctx
        t = _time.perf_counter()
        _model = _os.environ.get("WC_LLM_MODEL", "qwen3:14b")
        _host = _os.environ.get("OLLAMA_HOST", "http://ollama:11434")
        # A short generate loads the runner into VRAM (keep_alive=-1) at the
        # num_ctx enrich/renderer use, computing no enrichment. Mirrors the
        # enrich call's options so the shared wordcracker:v2 runner isn't
        # rebuilt on a ctx flip when the first real enrich arrives (S-P2).
        _wresp = _requests.post(f"{_host}/api/generate", json={
            "model": _model,
            "prompt": "warmup",
            "stream": False,
            "keep_alive": -1,
            "options": {"temperature": 0, "num_ctx": get_model_ctx(_model)},
            "think": False,
        }, timeout=60)
        _wresp.raise_for_status()
        from scripts.v2.llm_response import final_text, response_body
        completion = response_body(_wresp)
        if not final_text(completion, generate=True):
            raise ValueError("incomplete warmup response")
        try:
            from scripts.v2.observability import log_llm_latency
            log_llm_latency("warmup", _model, get_model_ctx(_model),
                            completion)
        except Exception:
            pass
        print(f"[chat] ollama {_model} warmed in {_time.perf_counter()-t:.1f}s "
              f"(model-only generate, keep_alive=-1, num_ctx aligned)",
              file=_sys.stderr, flush=True)
    except Exception as e:
        print(f"[chat] ollama warmup failed (non-fatal): "
              f"{type(e).__name__}: {e}", file=_sys.stderr, flush=True)
    # S-B8: warmup complete (each step above is individually non-fatal, so we
    # always reach here) — flip readiness so /health.ready=true and the deploy
    # gate stops waiting and fires its probes against a warm runtime.
    _READY.set()
    print("[chat] warmup complete — /health ready=true", file=_sys.stderr, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8890)
    ap.add_argument("--no-warmup", action="store_true",
                    help="skip ChromaDB/SentenceTransformer warmup at startup")
    args = ap.parse_args()
    # S-B8: bind the listening socket FIRST so /health answers 200 (liveness)
    # immediately, then run _warmup() in a background daemon thread. /health
    # reports ready=false until that thread sets _READY at completion. This
    # inverts the old warm-before-bind sequencing: readiness is now an explicit
    # signal (the heavy-model loads), not a side effect of socket-bind timing,
    # so the deploy gate can wait on ready even after S-P2c trims the per-tool
    # result-warming dead-weight. See docs/v2/decisions.md → S-B8.
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"wordcracker chat on http://{args.host}:{args.port}/")
    if args.no_warmup:
        # Emergency escape hatch: nothing to warm, so report ready at once —
        # the server must never get stuck at ready=false and block the gate.
        _READY.set()
    else:
        threading.Thread(target=_warmup, name="warmup", daemon=True).start()
    srv.serve_forever()


if __name__ == "__main__":
    main()
