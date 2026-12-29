// Execute the same classic script served to both clients, with synthetic browser storage.
import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { Script } from "node:vm";

const script = new Script(readFileSync(new URL("../public/notebook.js", import.meta.url), "utf8"));
const key = "wc.test";
const plain = value => JSON.parse(JSON.stringify(value));
const wire = (id, overrides = {}) => ({
  version: 1, result: { id, parent_id: null, kind: "words", intent: "book_vocab", action: "query",
    words: ["Sea", "FOG", "sea"], scope: {intent: "book_vocab", book_id: "PG345"}, ...overrides }
});
const table = () => ({
  tool: "word_usage", columns: ["word", "count", "checked", "rate"],
  rows: [["sea", 27, false, null], ["fog", 6, true, 1.25]]
});
const words = n => Array.from({length: n}, (_, i) =>
  "w" + String.fromCharCode(97 + Math.floor(i / 26), 97 + i % 26));

function store() {
  const values = new Map();
  return {
    getItem: k => values.get(k) ?? null,
    setItem(k, v) { values.set(k, v); },
    removeItem(k) { values.delete(k); },
  };
}

function tab(localStorage = store(), storageKey = key) {
  const listeners = new Set();
  const window = {
    get localStorage() {
      if (localStorage === null) throw Error("access denied");
      return localStorage;
    },
    addEventListener(name, fn) { if (name === "storage") listeners.add(fn); },
    removeEventListener(name, fn) { if (name === "storage") listeners.delete(fn); }
  };
  script.runInNewContext({window, TextEncoder});
  const model = window.WCNotebook.create({key: storageKey});
  return {model, listeners, fire(oldValue, eventKey = storageKey) {
    const event = {key: eventKey, oldValue, newValue: localStorage.getItem(eventKey), storageArea: localStorage};
    listeners.forEach(fn => fn(event));
  }};
}

test("immutable inputs, wire context and lineage survive branch changes and reload", () => {
  const storage = store();
  const {model: m} = tab(storage);
  const extra = table();
  extra.col_meta = {word: {kind: "word"}};
  const payload = wire("root", {tables: [extra]});
  payload.result.scope.pos_filter = ["NOUN"];
  assert.equal(m.commit(payload, "Which words?", "Original **answer**"), true);
  payload.result.words[0] = "altered";
  payload.result.scope.pos_filter[0] = "VERB";
  extra.rows[0][1] = -1;
  const first = m.get();
  assert.equal(first.persistent, true);
  assert.deepEqual(plain(first.items[0].tables), [table()]);
  assert.throws(() => first.items[0].tables[0].rows[0][0] = "changed");
  assert.throws(() => first.items.push({}));
  assert.throws(() => first.items[0].scope.pos_filter.push("ADJ"));
  assert.equal(m.select(["FOG", "fog"]), true);
  const context = m.context();
  assert.deepEqual(plain(context), {version: 1, source: {id: "root", words: ["sea", "fog"],
    scope: {intent: "book_vocab", book_id: "PG345", pos_filter: ["NOUN"]}}, selected: ["fog"]});
  context.selected.length = 0;
  context.source.words.pop();
  context.source.scope.pos_filter[0] = "ADV";
  assert.deepEqual(plain(m.context().selected), ["fog"]);
  assert.deepEqual(plain(m.context().source.words), ["sea", "fog"]);
  assert.equal(m.context().source.scope.pos_filter[0], "NOUN");
  assert.deepEqual(plain(first.selected), []);
  assert.equal(m.commit(wire("one", {parent_id: "root", action: "common", words: ["fog"]}), "Filter", "fog"), true);
  assert.equal(m.get().selected.length, 0);
  assert.equal(m.activate("root"), true);
  assert.equal(m.commit(wire("two", {parent_id: "root", action: "translate"}), "Translate", ""), true);
  assert.equal(m.select(["sea"]), true);
  const after = tab(storage).model;
  assert.deepEqual(plain(after.get()), plain(m.get()));
  assert.deepEqual(plain(after.get().items.map(i => [i.id, i.parent_id, i.action])),
    [["root", null, "query"], ["one", "root", "common"], ["two", "root", "translate"]]);
  assert.equal(after.activate("root"), true);
  assert.deepEqual(plain(after.context().selected), []);
  assert.equal(after.get().items[0].answer_md, "Original **answer**");
  assert.equal(after.get().items[0].question, "Which words?");
  assert.equal(after.activate(null), true);
  assert.deepEqual(plain(after.context()), {version: 1, source: null, selected: []});
});

test("scope-only results, empty data answers and keep/null semantics", () => {
  const {model:m} = tab();
  const body = wire("edition", {kind:"scope", words: []});
  assert.equal(m.commit(body, "Top", "", [table()]), true);
  assert.deepEqual(plain(m.get().items[0].tables), [table()]);
  assert.equal(m.commit({version: 1, result: null, keep: true}, "", ""), true);
  assert.equal(m.context().source.id, "edition");
  assert.equal(m.select(["sea"]), false);
  assert.equal(m.commit({version: 1, result: null}, "", ""), true);
  assert.equal(m.context().source, null);
  assert.equal(m.get().items.length, 1);
  assert.equal(m.activate("missing"), false);
});

test("collection editing is distinct from opened immutable snapshots and survives chat clears", () => {
  const storage = store();
  const m = tab(storage).model;
  assert.equal(m.save("  Берег  ", []), true);
  assert.equal(m.open("Берег"), false);
  assert.equal(m.save("Берег", ["Sky", "shore", "SKY"]), true);
  assert.equal(m.save("Берег", ["shore", "well-known", "don't", "isn’t"]), true);
  assert.equal(m.open("Берег"), true);
  const item = m.get().items[0];
  assert.equal(item.question, "Берег");
  assert.equal(item.kind, "collection");
  assert.equal(item.parent_id, null);
  assert.deepEqual(plain(m.context().source.scope), {});
  assert.deepEqual(plain(item.words), ["sky", "shore", "well-known", "don't", "isn’t"]);
  assert.equal(m.remove("Берег", ["SKY", "shore"]), true);
  assert.equal(m.rename("Берег", "Море"), true);
  assert.equal(m.save("Формы", ["sea"]), true);
  assert.equal(m.rename("Формы", "Море"), false);
  assert.equal(m.remove("Формы"), true);
  assert.equal(item.words.length, 5);
  assert.equal(m.clear(), true);
  assert.equal(m.get().items.length, 0);
  const next = tab(storage).model;
  assert.equal(next.get().activeId, null);
  assert.deepEqual(plain(next.get().collections), [{name:"Море", words:["well-known", "don't", "isn’t"]}]);
  assert.equal(next.open("Море"), true);
  assert.notEqual(next.get().activeId, item.id);
  assert.equal(next.remove("Море"), true);
  assert.equal(next.get().collections.length, 0);
  assert.equal(next.context().source.words.length, 3);
});

test("invalid and conflicting snapshots never partly replace a valid answer", () => {
  const storage = store(), m = tab(storage).model;
  assert.ok(m.commit(wire("ok"), "question", "answer"));
  assert.ok(m.select(["fog"]));
  const saved = storage.getItem(key);
  const cycle = {};
  cycle.next = cycle;
  for (const input of [
    null, {version: 2, result:null}, {version: 1}, {...wire("x"), partial:true},
    wire("same", {parent_id:"same"}), wire("x", {partial:true}),
    wire("ok", {words:["other"]}), wire("bad id"), wire("x".repeat(65)),
    wire("kind", {kind: "collection"}), wire("bad", {action: {}}),
    wire("bad", {scope:cycle}), wire("bad", {scope:{n:NaN}}),
    wire("bad", {scope:{x:"я".repeat(4000)}}), wire("bad", {scope:JSON.parse('{"__proto__":{}}')}),
    wire("bad", {tables:[{...table(), rows:[["missing columns"]]}]}),
    wire("bad", {tables:[{...table(), rows:[["sea", Infinity, true, null]]}]}),
    ...[[], words(201), ["b".repeat(101)], ["sea", "two words"], ["co--op"], ["a1"], ["a’"], [null]]
      .map(w => wire("bad", {words:w})),
  ]) {
    assert.equal(m.commit(input, "Q", "A"), false);
    assert.equal(m.get().items.length, 1);
    assert.equal(m.get().activeId, "ok");
    assert.ok(m.get().notice);
    assert.equal(storage.getItem(key), saved);
  }
  assert.equal(m.select(["missing"]), false);
  assert.deepEqual(plain(m.get().selected), ["fog"]);
  assert.equal(m.save("   ", ["a"]), false);
  assert.equal(m.save("a".repeat(81), []), false);
  assert.equal(m.save("List", words(200)), true);
  assert.equal(m.save("List", ["extra"]), false);
  assert.equal(m.get().collections[0].words.length, 200);
});

test("an oversize optional table is omitted with a notice but the answer remains exact", () => {
  const storage = store(), m = tab(storage).model;
  const large = {tool:"words", columns:["label"], rows:[["я".repeat(32768)]]};
  assert.ok(m.commit(wire("one", {tables:[large]}), "question", "complete"));
  assert.match(m.get().notice, /64/);
  const item = tab(storage).model.get().items[0];
  assert.equal(item.answer_md, "complete");
  assert.equal(item.tables, undefined);
});

test("history limits preserve active branch and collections, huge records reject atomically", () => {
  const storage = store(), m = tab(storage).model;
  m.save("Saved", ["fog"]);
  m.commit(wire("root"), "root", "answer");
  for (let n=1; n<150; n++) assert.ok(m.commit(wire("c"+n), "Q", "A"));
  assert.equal(m.get().items.length, 150);
  m.activate("root");
  assert.ok(m.commit(wire("child", {parent_id:"root"}), "Q", "A"));
  assert.equal(m.get().items.length, 150);
  assert.equal(m.get().items[0].id, "root");
  assert.equal(m.get().items[1].id, "c2");
  assert.match(m.get().notice, /лимит/);
  const saved = storage.getItem(key);
  assert.equal(m.commit(wire("tooLarge"), "Q", "я".repeat(1100000)), false);
  assert.equal(storage.getItem(key), saved);
  assert.ok(m.commit(wire("large"), "Q", "я".repeat(600000)));
  assert.ok(m.commit(wire("large2"), "Q", "я".repeat(600000)));
  const restored = tab(storage).model.get();
  assert.equal(restored.items.length, 1);
  assert.equal(restored.items[0].answer_md.length, 600000);
  assert.equal(restored.collections[0].name, "Saved");
});

test("read denial, corrupt snapshots and a future format never overwrite an existing notebook", () => {
  const disabled = tab(null).model;
  assert.ok(disabled.save("offline", ["sea"]));
  assert.ok(disabled.open("offline"));
  assert.equal(disabled.context().source.words[0], "sea");
  assert.equal(disabled.get().persistent, false);
  assert.ok(disabled.get().notice);
  const storage = store();
  const invalid = [
    "invalid JSON", JSON.stringify({version:2,items:[],activeId:null,collections:[],selected:[]}),
    JSON.stringify({version:1,items:[],activeId:"bad",collections:[],selected:["foo"]}),
    JSON.stringify({version:1,items:[],activeId:null,collections:[{name:"bad",words:["?"]}],selected:[]}),
  ];
  for (const raw of invalid) {
    storage.setItem(key,raw);
    const m = tab(storage).model;
    assert.equal(m.get().persistent,false);
    assert.match(m.get().notice,/перезаписаны/);
    assert.ok(m.save("temporary", ["word"]));
    assert.ok(m.clear());
    assert.equal(storage.getItem(key),raw);
  }
});

test("quota failure keeps the last durable copy and the full new session in memory", async () => {
  const storage = store(), m = tab(storage).model;
  assert.ok(m.commit(wire("one"),"Q","A"));
  const previous = storage.getItem(key);
  const original = storage.setItem;
  storage.setItem = () => { throw Error("QuotaExceededError"); };
  assert.ok(m.commit(wire("two"), "Q", "A"));
  storage.setItem = original;
  assert.ok(m.save("offline", ["sky"]));
  assert.equal(m.get().persistent,false);
  assert.match(m.get().notice,/вкладке/);
  assert.equal(await m.flush(),false);
  assert.equal(m.get().items.length,2);
  assert.equal(storage.getItem(key),previous);
  assert.equal(tab(storage).model.get().items.length,1);
});

test("two tabs rebase additions, retain independent cursors and reject a stale destructive edit", () => {
  const storage = store();
  const a = tab(storage).model;
  a.commit(wire("a"), "A", "first");
  a.save("Book", ["sea"]);
  const b = tab(storage).model;
  b.commit(wire("b"), "B", "second");
  b.save("Book", ["storm"]);
  assert.equal(a.remove("Book"),false);
  assert.deepEqual(plain(a.get().collections[0].words), ["sea","storm"]);
  assert.equal(a.context().source.id,"a");
  a.select(["FOG"]);
  b.save("Book", ["sky"]);
  a.save("Book", ["river"]);
  const restored = tab(storage).model.get();
  assert.deepEqual(plain(restored.collections[0].words),["sea","storm","sky","river"]);
  assert.deepEqual(plain(restored.items.map(r => r.id)),["a","b"]);
  assert.deepEqual(plain(a.get().selected),["fog"]);
  assert.equal(b.context().source.id,"b");
  assert.deepEqual(plain(b.get().selected),[]);
  b.commit(wire("new"),"new","new");
  assert.ok(a.clear());
  assert.deepEqual(plain(a.get().items.map(r => r.id)),["new"]);
  assert.equal(a.get().collections.length,1);
  assert.match(a.get().notice,/из другой вкладки/);
});

test("storage notifications never activate another tab's result and teardown stops subscriptions", () => {
  const storage = store(), a = tab(storage), b = tab(storage);
  const seen = [];
  const stop = b.model.subscribe(s => seen.push(s));
  a.model.commit(wire("new"),"Q","A");
  b.fire(null, "other");
  assert.equal(seen.length,0);
  b.fire(null);
  assert.equal(seen.length,1);
  assert.equal(seen[0].items[0].id,"new");
  assert.equal(seen[0].activeId,null);
  stop();
  b.model.activate("new");
  b.model.select(["fog"]);
  const before = storage.getItem(key);
  a.model.clear();
  b.fire(before);
  assert.equal(b.model.get().activeId,null);
  assert.equal(b.model.get().selected.length,0);
  assert.equal(seen.length,1);
  b.model.destroy();
  assert.equal(b.listeners.size,0);
  assert.equal(b.model.save("inactive",[]),false);
});

test("late interleaving during a local save retries against a fresh revision", () => {
  const storage = store(), a = tab(storage), b = tab(storage);
  const get = storage.getItem.bind(storage);
  let reads = 0;
  storage.getItem = k => {
    if (++reads === 2) b.model.save("other", ["sea"]);
    return get(k);
  };
  assert.ok(a.model.save("mine", ["river"]));
  assert.deepEqual(plain(tab(storage).model.get().collections.map(c => c.name)), ["other","mine"]);
});

test("a conflicting write from a sibling revision preserves the local unsaved tab", () => {
  const storage = store(), a = tab(storage);
  a.model.commit(wire("a"), "A","A");
  const sibling = store();
  tab(sibling).model.commit(wire("b"), "B","B");
  storage.setItem(key, sibling.getItem(key));
  a.fire(null);
  assert.equal(a.model.get().activeId,"a");
  assert.equal(a.model.get().persistent,false);
  assert.match(a.model.get().notice,/одновременно/);
  a.model.save("local", ["fog"]);
  assert.equal(storage.getItem(key), sibling.getItem(key));
});

test("separate keys and list limits do not interfere", () => {
  const storage = store(), a = tab(storage,"one").model, b = tab(storage,"two").model;
  for (let n=0; n<50; n++) assert.ok(a.save("list"+n,[]));
  assert.equal(a.save("overflow",["sea"]),false);
  assert.equal(a.get().collections.length,50);
  assert.equal(b.get().collections.length,0);
  assert.ok(b.save("other",["sky"]));
  assert.deepEqual(plain(tab(storage,"two").model.get().collections), [{name:"other",words:["sky"]}]);
});


function signedIn(options) {
  const guards = new Set();
  let reads = 0;
  const window = {
    get localStorage() { reads++; throw Error("no access permitted"); },
    addEventListener(type, fn) { assert.equal(type,"beforeunload"); guards.add(fn); },
    removeEventListener(type, fn) { assert.equal(type,"beforeunload"); guards.delete(fn); },
  };
  script.runInNewContext({window, TextEncoder});
  const model = window.WCNotebook.remote({state:null, revision:0, ...options});
  return {model, guards, reads: () => reads, wouldWarn() {
    const event = {preventDefault(){this.cancelled=true;}};
    for (const fn of guards) fn(event);
    return event.cancelled === true;
  }};
}

const tick = () => new Promise(resolve => setImmediate(resolve));

test("decode a full 2 MiB remote state, reserve 64 bytes for the POST envelope on save", async () => {
  const limit = 2 * 1024 * 1024;
  const state = {items:[{...wire("one",{words:["fog"]}).result,question:"Q",answer_md:"я"}],
    collections:[],activeId:"one",selected:[]};
  state.items[0].answer_md += "x".repeat(limit - Buffer.byteLength(JSON.stringify(state)));
  assert.equal(Buffer.byteLength(JSON.stringify(state)), limit);
  const writes = [];
  const {model} = signedIn({state, save:async (data,v) => {
    writes.push(data);
    return {revision:v+1};
  }});
  assert.equal(model.get().items[0].answer_md,state.items[0].answer_md);
  assert.equal(model.select([]), false);
  assert.match(model.get().notice,/не помещается/);
  assert.equal(writes.length,0);
  state.items[0].answer_md = state.items[0].answer_md.slice(0,-64);
  const {model:exact} = signedIn({state, save:async (data,v) => {
    writes.push(data);
    return {revision:v+1};
  }});
  assert.ok(exact.select([]));
  assert.ok(await exact.flush());
  assert.equal(Buffer.byteLength(JSON.stringify(writes[0])),limit-64);
  assert.ok(Buffer.byteLength(JSON.stringify({state:writes[0],revision:Number.MAX_SAFE_INTEGER})) <= limit);
  assert.equal(exact.select(["fog"]),false);
  assert.ok(exact.commit(wire("next"), "Q", "OK"));
  assert.ok(await exact.flush());
  assert.equal(writes.length,2);
  assert.equal(writes[1].items.length,1);
  assert.equal(writes[1].items[0].id,"next");
});

test("remote edit bursts coalesce, serialize revisions and hydrate on another device without localStorage", async () => {
  const writes = [], resolve = [];
  const account = signedIn({save(data, revision) {
    writes.push({data,revision});
    return new Promise(done => resolve.push(done));
  }});
  const m = account.model;
  assert.equal(m.get().remote,true);
  assert.equal(m.get().persistent,true);
  assert.equal(await m.flush(),true);
  m.commit(wire("first",{tables:[table()]}),"Q","A");
  m.select(["sea"]);
  m.save("initial", ["fog"]);
  const saving = m.flush();
  assert.equal(m.get().dirty,true);
  assert.equal(m.get().saving,true);
  assert.equal(account.wouldWarn(),true);
  await tick();
  assert.equal(writes.length,1);
  assert.equal(writes[0].revision,0);
  assert.deepEqual(Object.keys(writes[0].data).sort(),["activeId","collections","items","selected"]);
  assert.deepEqual(plain(writes[0].data.selected),["sea"]);
  m.commit(wire("second",{parent_id:"first"}),"Q2","A2");
  m.save("initial",["sky"]);
  m.select(["fog"]);
  await tick();
  assert.equal(writes.length,1);
  assert.equal(writes[0].data.items.length,1);
  resolve[0]({revision:1});
  await tick();
  assert.equal(writes.length,2);
  assert.equal(writes[1].revision,1);
  assert.deepEqual(plain(writes[1].data.collections[0].words),["fog","sky"]);
  resolve[1]({revision:2});
  assert.equal(await saving,true);
  assert.equal(m.get().dirty,false);
  assert.equal(m.get().saving,false);
  assert.equal(account.wouldWarn(),false);
  assert.equal(account.guards.size,0);
  const device = signedIn({state:writes[1].data,revision:2,save:async (_,v)=>({revision:v+1})});
  assert.deepEqual(plain(m.get()),plain(device.model.get()));
  writes[1].data.items[0].words.push("untrusted");
  assert.equal(m.get().items[0].words.length,2);
  assert.equal(device.model.get().items[0].words.length,2);
  assert.equal(account.reads()+device.reads(),0);
});

test("a transient save failure is visible and an explicit retry sends the unchanged revision", async () => {
  const revisions = [];
  const account = signedIn({revision:7,save:async (_,revision)=>{
    revisions.push(revision);
    if (revisions.length === 1) throw Error("private diagnostic");
    return {revision:8};
  }});
  const m = account.model;
  m.save("one", ["sea"]);
  assert.equal(await m.flush(),false);
  assert.deepEqual(revisions,[7]);
  assert.equal(account.wouldWarn(),true);
  assert.equal(m.get().persistent,false);
  assert.equal(m.get().blocked,false);
  assert.match(m.get().notice,/соединение/);
  assert.doesNotMatch(m.get().notice,/private/);
  assert.equal(await m.flush(),true);
  assert.deepEqual(revisions,[7,7]);
  assert.equal(account.wouldWarn(),false);
  assert.equal(m.get().persistent,true);
  assert.equal(m.get().notice,"");
  assert.equal(account.reads(),0);
});

for (const status of [401,403,409]) {
  test("remote "+status+" blocks overwrites, retains unsaved work and permits teardown", async () => {
    let calls=0, expired=0;
    const account = signedIn({save:async ()=>{calls++; throw {status};},onExpired(){ expired++; }});
    const m = account.model;
    m.commit(wire("old"),"Q","A");
    assert.equal(await m.flush(),false);
    assert.equal(expired,status===409 ? 0 : 1);
    assert.equal(calls,1);
    assert.equal(m.get().blocked,true);
    assert.equal(m.get().persistent,false);
    assert.ok(m.get().notice);
    assert.equal(account.wouldWarn(),true);
    m.save("unsaved",["sky"]);
    assert.equal(await m.flush(),false);
    assert.equal(calls,1);
    assert.equal(m.get().collections.length,1);
    m.destroy();
    assert.equal(account.guards.size,0);
    assert.equal(m.get().items.length,0);
    assert.equal(m.get().collections.length,0);
    assert.equal(m.context().source,null);
    assert.equal(account.reads(),0);
  });
}

test("destroyed sessions cannot start queued writes or react to late errors", async () => {
  let calls = 0, expired = 0, reject;
  const options = {save(){calls++;return new Promise((_,fail)=>{ reject=fail; });},onExpired(){expired++;}};
  const a = signedIn(options);
  a.model.save("A",["fog"]);
  a.model.destroy();
  await tick();
  assert.equal(calls,0);
  const b = signedIn(options);
  b.model.save("B",["sea"]);
  const wait = b.model.flush();
  await tick();
  assert.equal(calls,1);
  b.model.save("B",["sky"]);
  b.model.destroy();
  const c = signedIn(options);
  reject({status:401});
  assert.equal(await wait,false);
  assert.equal(expired,0);
  assert.equal(calls,1);
  assert.equal(c.model.get().collections.length,0);
  assert.equal(c.model.get().notice,"");
  assert.equal(b.guards.size,0);
});

test("an invalid remote document never bootstraps a blank overwrite", () => {
  assert.throws(() => signedIn({state:{items:[]},save:async()=>({revision:1})}));
  assert.throws(() => signedIn({revision:-1,save:async()=>({revision:1})}));
});

test("keep, invalid and over-budget results never advance an account's revision", async () => {
  const writes = [];
  const {model:m} = signedIn({save:async (data,v) => {
    writes.push({data,v});
    return {revision:v+1};
  }});
  assert.ok(m.commit({version:1,result:null},"Q","A"));
  assert.ok(m.commit(wire("good"),"Q","A"));
  assert.ok(await m.flush());
  assert.ok(m.commit({version:1,result:null,keep:true},"Q","A"));
  assert.equal(m.commit(wire("invalid id"),"Q","A"),false);
  assert.equal(m.commit(wire("tooLarge"),"Q","я".repeat(1100000)),false);
  assert.equal(m.get().activeId,"good");
  assert.ok(await m.flush());
  assert.equal(writes.length,1);
  assert.ok(m.commit({version:1,result:null},"Q","A"));
  assert.ok(await m.flush());
  assert.equal(writes[1].v,1);
  assert.equal(writes[1].data.activeId,null);
  assert.equal(writes[1].data.items[0].id,"good");
});

test("a malformed or stale acknowledgement cannot mark a dirty account as saved", async () => {
  for (const ack of [undefined, {}, {revision:0}, {revision:4.2}]) {
    const account = signedIn({save:async () => ack});
    account.model.save("list",["sea"]);
    assert.equal(await account.model.flush(),false);
    assert.equal(account.model.get().persistent,false);
    assert.equal(account.wouldWarn(),true);
    account.model.destroy();
  }
});
