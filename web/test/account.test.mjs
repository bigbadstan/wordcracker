import test from "node:test";
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {Script} from "node:vm";

const script = new Script(readFileSync(new URL("../public/account.js",import.meta.url),"utf8"));
async function restore(items) {
  const window = {WCNotebook:{create:()=>({get:()=>({items})})}};
  const document = {getElementById:()=>null,body:{classList:{remove(){}}}};
  const fetch = async () => new Response(JSON.stringify({mode:"local"}));
  script.runInNewContext({window,document,fetch,TextEncoder,AbortController,AbortSignal});
  await window.WCAccount.start("test",()=>{});
  return JSON.parse(JSON.stringify(window.WCAccount.history()));
}

test("restored history keeps the newest contiguous pairs within the UTF-8 and turn caps",async()=>{
  const items=Array.from({length:30},(_,n)=>({question:"Вопрос "+n,answer_md:"Ответ"}));
  const recent=await restore(items);
  assert.equal(recent.length,50);
  assert.equal(recent[0].content,"Вопрос 5");
  for(const item of items) item.answer_md='я"\n'.repeat(500);
  const history=await restore(items);
  const size=turns=>Buffer.byteLength(JSON.stringify(turns))+4*turns.length;
  assert.ok(size(history)<=65536);
  assert.ok(size([...history,...history.slice(-2)])>65536);
  assert.equal(history.length%2,0);
  assert.equal(history.at(-2).content,"Вопрос 29");
  const pair=await restore(items.slice(-1));
  items.at(-1).answer_md+="x".repeat(65536-size(pair));
  assert.equal(size(await restore(items)),65536);
  items.at(-1).answer_md+="x";
  assert.deepEqual(await restore(items),[]);
});
