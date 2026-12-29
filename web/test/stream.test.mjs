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
