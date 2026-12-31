// QA 3.0.4, WC-05. Runs the functions of the real chat page on a small DOM.
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import test from "node:test";
import vm from "node:vm";

const page = readFileSync(new URL("../../scripts/chat_server.py", import.meta.url), "utf8");
const pick = (from, to) => {
  const a = page.indexOf(from), b = page.indexOf(to, a);
  assert.ok(a >= 0 && b > a, from);
  return page.slice(a, b);
};
const source = pick("function addTrace(", "function renderError(") + pick("// restore history\n", "renderSuggestions();");

class Node {
  constructor(tag) { this.tag = tag; this.children = []; this.className = ""; this.own = "";
    this.classList = {add: c => { this.className += " " + c; }}; }
  set textContent(v) { this.own = String(v); this.children = []; }
  get textContent() { return this.own + this.children.map(c => c.textContent).join(" "); }
  append(...n) { this.children.push(...n); }
  appendChild(n) { this.children.push(n); return n; }
  prepend(...n) { this.children.unshift(...n); }
  setAttribute() {}
  all(test) { return this.children.flatMap(c => [...(test(c) ? [c] : []), ...c.all(test)]); }
}

function open(turns, items, prompt = () => "комментарий") {
  const log = new Node("div"), copied = [], sent = [];
  const env = {
    log, document: {createElement: tag => new Node(tag)}, console, setTimeout: () => 0, Set, JSON, Number, String,
    window: {prompt}, navigator: {clipboard: {writeText: async t => { copied.push(t); }}},
    renderAnswer: (el, text) => { el.textContent = text; },
    notebook: {get: () => ({items})}, loadHistory: () => turns,
    WCAccount: {signal: null, authHeaders: () => ({"X-WC-CSRF": "t"}), check: r => r},
    fetch: async (url, init) => { sent.push([url, JSON.parse(init.body)]); return {ok: true, json: async () => ({id: "f1"})}; },
  };
  vm.runInNewContext(source, env);
  return {log, copied, sent, answers: log.children.filter(c => c.className.includes("assistant"))};
}
const buttons = n => n.all(c => c.tag === "button");
const turns = [{role: "user", content: "Топ-5"}, {role: "assistant", content: "| think |"},
  {role: "user", content: "Старый вопрос"}, {role: "assistant", content: "Старый ответ"}];
const items = [{question: "Топ-5", answer_md: "| think |", intent: "author_vocab", tables: [{tool: "affinity_by_author"}]}];

test("a restored answer keeps copy, feedback and an explanation", async () => {
  const {answers, copied, sent} = open(turns, items);
  assert.equal(answers.length, 2);
  for (const a of answers) {
    assert.deepEqual(buttons(a).map(b => b.textContent), ["Копировать", "Сообщить об ошибке"]);
    const [details] = a.all(c => c.tag === "details");
    assert.match(details.textContent, /Как получен ответ/);
    assert.match(details.textContent, /не сохраняется после обновления/);
  }
  assert.match(answers[0].textContent, /author_vocab · Источники · affinity_by_author/);
  // No saved record, so no invented source.
  assert.doesNotMatch(answers[1].textContent, /Источники|«Ответ»/);
  await buttons(answers[0])[0].onclick();
  assert.deepEqual(copied, ["| think |"]);
  await buttons(answers[0])[1].onclick();
  const [url, report] = sent[0];
  assert.equal(url, "/api/flag_bad_answer");
  assert.equal(report.question, "Топ-5");
  assert.equal(report.answer, "| think |");
  assert.equal(report.intent, "author_vocab");
  assert.equal(report.user_note, "комментарий");
});

test("opening the feedback form and cancelling sends nothing", async () => {
  const {answers, sent} = open(turns, items, () => null);
  await buttons(answers[0])[1].onclick();
  assert.equal(sent.length, 0);
  assert.equal(buttons(answers[0])[1].textContent, "Сообщить об ошибке");
});
