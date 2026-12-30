import test from "node:test";
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {Script} from "node:vm";

const script = new Script(readFileSync(new URL("../public/account.js",import.meta.url),"utf8"));
async function account(items) {
  const window = {WCNotebook:{create:()=>({get:()=>({items})})}};
  const document = {getElementById:()=>null,body:{classList:{remove(){}}}};
  const fetch = async () => new Response(JSON.stringify({mode:"local"}));
  script.runInNewContext({window,document,fetch,TextEncoder,AbortController,AbortSignal});
  await window.WCAccount.start("test",()=>{});
  return window.WCAccount;
}
async function restore(items) {
  return JSON.parse(JSON.stringify((await account(items)).history()));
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

const notebook = {version:1,source:{id:"active",words:["fog"],scope:{}},selected:[]};
const pairs = [
  {question:"Старый вопрос",answer_md:"Ответ другой ветки"},
  {question:"Книги Уэллса",answer_md:"Под фамилией Уэллс в корпусе несколько авторов. Wells, H. G."},
];

test("typed questions and actions omit history without touching the local transcript",async()=>{
  const {history,requestHistory}=await account(pairs);
  const turns=history(), before=JSON.stringify(turns);
  for(const source of [notebook.source,null]) {
    const context={...notebook,source};
    for(const question of ["Какие слова частые?", "Переведи их", "повтори ещё раз", "Wells, Basil"]) {
      assert.equal(requestHistory(question,turns,context).length,0);
    }
    for(const question of ["repeat", "Wells, H. G."]) {
      assert.equal(requestHistory(question,turns,{...context,action:"usage"}).length,0);
    }
  }
  assert.equal(JSON.stringify(turns),before);
  assert.equal(JSON.stringify(history()),before);
  for(const legacy of [undefined,null,{version:2}]) {
    assert.equal(requestHistory("Частотность",turns,legacy),turns);
  }
});

test("only an immediate repeat or an offered canonical author uses the latest complete pair",async()=>{
  const {history,requestHistory}=await account(pairs);
  const turns=history();
  for(const q of ["повтори", "ПОВТОРИТЕ!", "снова", "повтор", "перепиши?", "перескажи", "repeat",
      "Say it again.", "say  again", "Wells, H. G.", "wells, h. g!", "Wells, H. G.?"]) {
    assert.deepEqual(requestHistory(q,turns,notebook),turns.slice(-2));
  }
  const later=[...turns,{role:"user",content:"новое"},{role:"assistant",content:"Wells, H. G."}];
  assert.equal(requestHistory("Wells, H. G.",later,notebook).length,0);
  for(const incomplete of [turns.slice(0,-1),turns.slice(-1),[...turns,{role:"user",content:"next"},
      {role:"assistant",content:" "}]]) {
    assert.equal(requestHistory("repeat",incomplete,notebook).length,0);
  }
});

test("repeat targets the selected result without falling back to another branch",async()=>{
  const selected={id:"active",...pairs[0]};
  const {history,requestHistory}=await account([selected,{id:"other",...pairs[1]}]);
  const turns=history();
  assert.deepEqual(JSON.parse(JSON.stringify(requestHistory("повтори",turns,notebook))),[
    {role:"user",content:selected.question},{role:"assistant",content:selected.answer_md}]);
  assert.equal(requestHistory("repeat",turns,{...notebook,source:{id:"gone"}}).length,0);
  for(const answer_md of ["", "  ", "я".repeat(40000)]){
    selected.answer_md=answer_md;
    assert.equal(requestHistory("repeat",turns,notebook).length,0);
  }
});
