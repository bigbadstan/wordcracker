// Run against the same TypeScript modules Vite serves. All HTTP is synthetic.
import { after, beforeEach, test } from "node:test";
import assert from "node:assert/strict";
import { createServer } from "vite";

const vite = await createServer({
  configFile: false, server: { middlewareMode: true, hmr: false },
  optimizeDeps: { noDiscovery: true },
});
const { useChat } = await vite.ssrLoadModule("/src/store.ts");
const state = useChat.getState;
const original = globalThis.fetch;
after(async () => {
  globalThis.fetch = original;
  await vite.close();
});
beforeEach(() => useChat.setState(useChat.getInitialState(), true));

const frame = (event, data) => `event: ${event}\r\ndata: ${JSON.stringify(data)}\r\n\r\n`;
const draft = frame("token", { delta: "draft" });
const done = (data = {}) => frame("done", {
  stop_reason: "complete", answer_md: "итог", data_only: false,
  tables: [], tool_trace: [], ...data,
});

test("UTF-8 chunk boundaries, final replacement and history on follow-up", async () => {
  const requests = [];
  globalThis.fetch = async (_, init) => {
    requests.push(JSON.parse(init.body));
    const bytes = new TextEncoder().encode(": keepalive\n\n" + draft + done());
    return new Response(new ReadableStream({
      start(ctrl) {
        for (const byte of bytes) ctrl.enqueue(Uint8Array.of(byte));
        ctrl.close();
      },
    }));
  };
  await state().send("книги B1");
  assert.equal(state().answer, "итог");
  await state().send("британские");
  assert.deepEqual(requests[1].history, [
    { role: "user", content: "книги B1" }, { role: "assistant", content: "итог" },
  ]);
});

for (const [name, body] of Object.entries({
  "EOF before first token": "",
  "EOF after token": draft,
  "unframed done": draft + done().trim(),
  "bad JSON before done": draft + "data: {\n\n" + done(),
  "missing final answer": draft + done({ answer_md: undefined }),
  "missing stop reason": draft + done({ stop_reason: undefined }),
  "late error": draft + frame("error", { message: "private diagnostics" }) + done(),
  "failed done": draft + done({ stop_reason: "tool_error" }),
})) {
  test(name + " leaves no draft in history", async () => {
    globalThis.fetch = async () => new Response(body);
    await state().send("failure");
    assert.equal(state().status, "error");
    assert.doesNotMatch(state().error, /private diagnostics/);
    assert.notEqual(state().answer, "draft");
    let next;
    globalThis.fetch = async (_, init) => {
      next = JSON.parse(init.body);
      return new Response(done());
    };
    await state().send("retry");
    assert.deepEqual(next.history, []);
  });
}

test("abort permits immediate retry, stale response cannot replace it", async () => {
  let release;
  globalThis.fetch = () => new Promise(resolve => { release = resolve; });
  const first = state().send("first");
  state().abort();
  assert.equal(state().status, "idle");
  globalThis.fetch = async () => new Response(done());
  await state().send("retry");
  release(new Response(done({ answer_md: "stale" })));
  await first;
  assert.equal(state().answer, "итог");
  assert.equal(state().status, "done");
});

test("data_only allows empty final text and complete tables", async () => {
  const table = { tool: "test", columns: ["id"], rows: [["PG345"]] };
  globalThis.fetch = async () => new Response(done({ answer_md: "", data_only: true, tables: [table] }));
  state().setDataOnly(true);
  await state().send("data");
  assert.equal(state().status, "done");
  assert.equal(state().answer, "");
  assert.deepEqual(state().tables, [table]);
});

test("data-only word lists are available on the next textual follow-up", async () => {
  const table = { tool: "words", columns: ["count", "token"], col_meta: { token: { kind: "word" } },
    rows: [[8, "fog"], [4, "rain"], [1, "sun"]] };
  globalThis.fetch = async () => new Response(done({ answer_md: "", data_only: true, tables: [table] }));
  state().setDataOnly(true);
  await state().send("слова");
  state().setDataOnly(false);
  let history;
  globalThis.fetch = async (_, init) => {
    history = JSON.parse(init.body).history;
    return new Response(done());
  };
  await state().send("переведи эти слова");
  assert.equal(history[0].content, "слова");
  assert.equal(history[1].role, "assistant");
  assert.equal(history[1].content, "| Слово | count |\n| --- | --- |\n| fog | 8 |\n| rain | 4 |\n| sun | 1 |");
});

test("successive UTF-8 turns retain the newest whole pairs within both limits", async () => {
  for (const size of [6, 1800]) {
    state().clearHistory();
    const text = "я".repeat(size) + "\n\"";
    const expected = [];
    for (let i = 0; i < 30; i++) {
      globalThis.fetch = async (_, init) => {
        const { history } = JSON.parse(init.body);
        assert.deepEqual(history, expected.slice(-history.length));
        assert.equal(history.length % 2, 0);
        if (i) assert.ok(history.length >= 2);
        assert.ok(history.length <= 50);
        assert.ok(Buffer.byteLength(JSON.stringify(history)) + 4 * history.length <= 65536);
        return new Response(done({ answer_md: text + i }));
      };
      await state().send("вопрос " + i);
      assert.equal(state().status, "done");
      expected.push({role:"user",content:"вопрос " + i},{role:"assistant",content:text + i});
    }
  }
});

test("a partial answer stays labelled, a budget stop never enters history", async () => {
  globalThis.fetch = async () => new Response(frame("trace", {kind:"critic",status:"checked",verified:true})
    + done({ partial:true }));
  await state().send("words");
  assert.equal(state().partial, true);
  assert.equal(state().history.length, 2);
  globalThis.fetch = async () => new Response(done({stop_reason:"max_iterations", partial:true}));
  await state().send("translate");
  assert.match(state().error, /лимит/);
  assert.equal(state().history.length, 2);
  globalThis.fetch = async () => new Response(done());
  await state().send("retry");
  assert.equal(state().partial, false);
  assert.equal(state().history.length, 4);
});

test("a trace budget event cannot be upgraded to successful completion", async () => {
  globalThis.fetch = async () => new Response(frame("trace", {kind:"budget_exceeded"}) + done());
  await state().send("budget");
  assert.equal(state().status, "error");
  assert.deepEqual(state().history, []);
});
