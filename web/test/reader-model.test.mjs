import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { Script } from "node:vm";
const src = new Script(readFileSync(new URL("../public/notebook.js",import.meta.url),"utf8"));
const plain = v => JSON.parse(JSON.stringify(v));
function create(){
  const storage = new Map();
  const window = {localStorage:{getItem:k=>storage.get(k)??null, setItem:(k,v)=>storage.set(k,v)}};
  src.runInNewContext({window, TextEncoder});
  const load = () => window.WCNotebook.create({key:"t"});
  return {load, model:load(), remote:window.WCNotebook.remote};
}
const d = {author_name:"Doyle, Arthur Conan",author_label:"doyle"};
function add(m,id,scope,q,changes={}) {
  assert.equal(m.commit({version:1,result:{id,scope,words:[],kind:"scope",parent_id:null,
    action:"query",intent:scope.intent,...changes}},q,"Do not infer from this answer: Gatsby C2"),true);
}
test("reader derives interests without promoting a recommendation or a neighbor into evidence",()=>{
  const {model:m,load} = create();
  add(m,"s",{...d,intent:"author_closest",neighbors:["Thorne, Guy"]},"Doyle");
  add(m,"l",{...d,intent:"learning_books",cefr:"B2"},"У меня В2",{parent_id:"s",action:"edit"});
  add(m,"r",{...d,intent:"learning_books",cefr:"C1"},"C1",{action:"reader",
    tables:[{tool:"reader_books",columns:["pg_id","title"],rows:[["PG244","A Study in Scarlet"]]}]});
  const p = load().reader();
  assert.equal(p.level,"B2");
  assert.equal(p.results,2);
  assert.deepEqual(plain(p.authors),[{...d,name:d.author_name,count:1}]);
  assert.equal(p.books[0].count,0);
  assert.equal(p.read.length,0);
  assert.equal(m.context("Теперь В1").params.cefr,"B1");
  assert.equal(m.context("Теперь В1").source.id,"r");
  assert.equal(m.context("Что мне почитать?").params.author_name,d.author_name);
  assert.equal(m.context("Книги Уайльда на B2").params,undefined);
});
test("reading after a comparison follows the selected pair unless the reader explicitly asks for the profile",()=>{
  const {model:m,load} = create();
  add(m,"d",{...d,intent:"author_closest"},"Doyle");
  m.setReader({level:"B1"});
  m.markKnown(["ghost"],true);
  const pair={intent:"author_compare",authors:["Poe, Edgar Allan","Lovecraft, H. P. (Howard Phillips)"]};
  add(m,"pair",pair,"Сравни По и Лавкрафта");
  const books={...pair,reading:true,cefr:"B2",top_n:3};
  add(m,"books",books,"А какие три книги на B2?",{intent:"book_readability_compare",parent_id:"pair",action:"edit"});
  const restored=load();
  assert.deepEqual(plain(restored.reader().authors),[{...d,name:d.author_name,count:1}]);
  for (const [id,scope] of [["books",books],["pair",pair],["books",books]]) {
    restored.activate(id);
    for (const q of ["Что мне почитать?", "Что мне почитать дальше?", "What should I read next?", "А у второго?"]) {
      const ctx=restored.context(q);
      assert.deepEqual(plain(ctx),{version:1,source:{id,scope,words:[]},selected:[]},q);
      ctx.source.scope.authors.reverse(); // The request must not mutate the saved order.
    }
    const personal=restored.context("Что мне почитать по моему профилю?");
    assert.equal(personal.source,null);
    assert.equal(personal.action,"reader");
    assert.equal(personal.params.author_name,d.author_name);
    assert.equal(personal.params.cefr,"B1");
    assert.deepEqual(plain(personal.params.known),["ghost"]);
  }
  restored.activate("d");
  assert.equal(restored.context("Что мне почитать?").params.author_name,d.author_name);
});
test("a selected 3.0.3 comparison lends only its original question to a reading follow-up",()=>{
  const {model:m,load} = create();
  const original="сравни По и Лавкрафта по стилю";
  const followup="а кого легче читать? и покажи пару книг с уровнем чтения";
  const old={intent:"author_compare"};
  add(m,"old",{},original,old);
  add(m,"other",{},"сравни Дойла и Стивенсона",old);
  add(m,"edit",{},"А вторую пару?",{...old,action:"edit",parent_id:"old"});
  add(m,"long",{},original.repeat(20),old);
  add(m,"doyle",{...d,intent:"author_closest"},"Doyle");
  m.setReader({level:"B2"});
  const restored=load();
  for (const id of ["doyle","edit","long",null]) {
    restored.activate(id);
    assert.equal(restored.context(followup).source?.compare_question,undefined);
  }
  restored.activate("old");
  for (const q of [original,"Что значит shadow?", "Переведи слово read", "Какие слова уровня B2?",
      "Покажи частотность слова books", "Сравни книги Твена и Уайльда", "Какой год рождения?", ""]) {
    assert.equal(restored.context(q).source.compare_question,undefined,q);
  }
  assert.equal(restored.context(followup,{action:"usage"}).source.compare_question,undefined);
  assert.equal(restored.context("Что мне почитать по профилю?").source,null);
  for (const q of [followup,"что мне почитать?","что мне почитать дальше?","Who is easier to read?", "А на В2?"]) {
    assert.deepEqual(plain(restored.context(q)),{version:1,selected:[],
      source:{id:"old",scope:{},words:[],compare_question:original}},q);
  }
  restored.activate("other");
  assert.equal(restored.context(followup).source.compare_question,"сравни Дойла и Стивенсона");
  restored.activate("old");
  assert.equal(load().context(followup).source.compare_question,original);
  assert.deepEqual(plain(restored.get().items[0].scope),{});
});
test("reader word signals, durable manual controls and opt out",()=>{
  const {model:m,load} = create();
  add(m,"a",{intent:"author_vocab",...d},"Doyle",{kind:"words",words:["house","bright"]});
  assert.equal(m.save("Тест",["mist","fog"]),true);
  assert.equal(m.markKnown(["FOG","house"],true),true);
  assert.equal(m.markRead("PG244",true),true);
  assert.equal(m.setReader({level:"B2"}),true);
  assert.deepEqual(plain(load().reader().focus),["mist","bright"]);
  const op=m.readerRequest(null);
  assert.deepEqual(plain(op.params),{cefr:"B2",known:["fog","house"],focus:["mist","bright"],read:["PG244"]});
  assert.equal(m.context("",op).source,null);
  assert.equal(m.context("Примеры").params,undefined);
  assert.equal(m.markRead("../../etc",true),false);
  assert.equal(m.setReader({level:"Z2"}),false);
  assert.equal(m.setReader({enabled:false}),true);
  assert.equal(m.readerRequest(),null);
  assert.equal(m.reader().authors.length,0);
  assert.deepEqual(plain(m.context("Подбери книги по моему профилю").params),{reason:"disabled"});
  assert.equal(m.resetReader(),true);
  assert.equal(load().reader().read.length,0);
  assert.equal(load().reader().known.length,0);
  assert.equal(load().reader().enabled,false);
  assert.equal(load().get().items.length,1);
  assert.equal(load().get().collections.length,1);
});
test("only manual reader settings travel in notebook sync",async()=>{
  const {remote}=create();
  let saved, revision=0;
  const m=remote({state:null, revision,save:async value=>{saved=value;return {revision:++revision};}});
  add(m,"d",{...d,intent:"learning_books",cefr:"B2"},"B2?");
  m.markKnown(["boat"],true);
  await m.flush();
  assert.deepEqual(plain(saved.reader),{enabled:true,level:"",known:["boat"],read:[]});
  const other=remote({state:saved, revision,save:async()=>({revision:++revision})});
  assert.equal(other.reader().level,"B2");
  assert.equal(other.reader().authors[0].name,d.author_name);
  other.clear();
  assert.equal(other.reader().level,"");
  assert.equal(other.reader().known[0],"boat");
  other.destroy();
  assert.equal(other.reader().known.length,0);
  assert.equal(other.readerRequest(),null);
});

test("reader edits use the current card and current marks, including an unrestricted author",()=>{
  const {model:m,load} = create();
  add(m,"s",{...d,intent:"author_closest"},"Doyle");
  m.setReader({level:"B2"});
  add(m,"r",{intent:"learning_books",lang_hint:"en",cefr:"B1"},"Что почитать?",{action:"reader"});
  m.markKnown(["straße","strasse"],true);
  m.markRead("PG244",true);
  const restored=load();
  for(const q of ["Теперь только 3","top 3","show the first 5 books","А у Уайльда?","by Oscar Wilde",
      "Подбери мне книги","без архаизмов","уровня C1","level С1"]){
    const ctx=restored.context(q);
    assert.equal(ctx.source.id,"r",q);
    assert.equal(ctx.params.followup,true,q);
    assert.equal(ctx.params.author_name,undefined,q);
    assert.equal(ctx.params.cefr,q.endsWith("1")?"C1":"B1",q);
    assert.equal(ctx.params.known.length,1);
    assert.deepEqual(plain(ctx.params.read),["PG244"]);
  }
  for(const q of ["у меня другой вопрос","а у нас что?","by the way, what is a sonnet?",
      "by the way","у них","by what measure","топ слов у Уайльда","у автора какие слова?"]){
    assert.equal(restored.context(q).params,undefined,q);
  }
  restored.setReader({enabled:false});
  assert.equal(restored.context("Только 3").params,undefined);
});
