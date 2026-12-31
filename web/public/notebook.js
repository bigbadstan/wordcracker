/* Shared by both chat clients. Signed-in notebooks never touch browser storage. */
(function (win) {
  "use strict";

  const MAX_HISTORY = 150, MAX_LISTS = 50, MAX_WORDS = 200;
  const MAX_BYTES = 2 * 1024 * 1024, TABLE_BYTES = 64 * 1024;
  const encoder = new TextEncoder();
  const bytes = text => encoder.encode(text).length;
  const encode = value => JSON.stringify(value);
  const idOK = id => typeof id === "string" && /^[a-zA-Z0-9_-]{1,64}$/.test(id);
  const newId = () => win.crypto?.randomUUID?.() ||
    "n_" + Date.now().toString(36) + "_" + Math.random().toString(36).slice(2);
  const blank = () => ({items: [], collections: [], activeId: null, selected: []});
  const has = (object, key) => Object.prototype.hasOwnProperty.call(object, key);
  const invalid = "Не удалось проверить данные результата.";
  const memory = "Изменения доступны только в этой вкладке до её закрытия.";
  const storageError = "Браузер не сохранил изменения. " + memory;
  const damaged = "Не удалось прочитать блокнот. Сохранённые данные не перезаписаны. " + memory;
  const conflict = "Блокнот изменился одновременно в двух вкладках. " + memory;
  const missing = "Результат или подборка больше не доступны.";
  const isObject = value => value !== null && typeof value === "object" && !Array.isArray(value);
  const isCell = value => value === null || Number.isFinite(value) ||
    typeof value === "string" || typeof value === "boolean";

  class Invalid extends Error {}
  function check(ok, message = invalid) {
    if (!ok) throw new Invalid(message);
  }

  function freeze(value) {
    if (value && typeof value === "object" && !Object.isFrozen(value)) {
      Object.values(value).forEach(freeze);
      Object.freeze(value);
    }
    return value;
  }

  // Detach from caller objects and keep the wire boundary strictly JSON.
  function copyScope(value, depth = 0) {
    check(depth <= 24);
    if (isCell(value)) return value;
    if (Array.isArray(value)) return Array.from(value, v => copyScope(v, depth + 1));
    check(isObject(value) && Object.prototype.toString.call(value) === "[object Object]");
    const result = {};
    for (const [key, v] of Object.entries(value)) {
      check(!["__proto__", "prototype", "constructor"].includes(key));
      result[key] = copyScope(v, depth + 1);
    }
    return result;
  }

  function wordList(values) {
    check(Array.isArray(values), "Укажите список слов.");
    const unique = new Set();
    for (const value of values) {
      check(typeof value === "string" && value.trim().length <= 100 &&
        /^[A-Za-zÀ-ÖØ-öø-ÿŒœŸ]+(?:['’\-][A-Za-zÀ-ÖØ-öø-ÿŒœŸ]+)*$/.test(value.trim()),
        "В списке есть недопустимое слово. Используйте латинские буквы, дефис или апостроф.");
      unique.add(value.trim().toLowerCase());
      check(unique.size <= MAX_WORDS, "Список может содержать до 200 разных слов.");
    }
    return [...unique];
  }

  function listName(name) {
    check(typeof name === "string" && name.trim() && Array.from(name.trim()).length <= 80 &&
      !/[\x00-\x1f\x7f]/.test(name), "Введите название подборки длиной до 80 символов.");
    return name.trim();
  }

  function tablesOf(tables) {
    check(Array.isArray(tables));
    return Array.from(tables, t => {
      check(isObject(t) && typeof t.tool === "string" && Array.isArray(t.columns) &&
        t.columns.length && Array.from(t.columns).every(c => typeof c === "string") && Array.isArray(t.rows));
      const rows = Array.from(t.rows, row => {
        check(Array.isArray(row) && row.length === t.columns.length && Array.from(row).every(isCell));
        return [...row];
      });
      return {tool: t.tool, columns: [...t.columns], rows};
    });
  }

  function snapshot(result, question, answer, tables, notes) {
    check(isObject(result) && !result.partial && idOK(result.id) &&
      (result.parent_id === null || idOK(result.parent_id) && result.parent_id !== result.id) &&
      ["scope", "words", "collection"].includes(result.kind) &&
      typeof result.intent === "string" && typeof result.action === "string" &&
      typeof question === "string" && typeof answer === "string" && isObject(result.scope));
    const scope = copyScope(result.scope);
    check(bytes(encode(scope)) <= 8000, "Слишком большой объём параметров результата.");
    const words = wordList(result.words);
    check(result.kind === "scope" || words.length);
    const item = {
      id: result.id, parent_id: result.parent_id, kind: result.kind,
      intent: result.intent, words, scope, action: result.action,
      question, answer_md: answer,
    };
    if (tables !== undefined) {
      const detached = tablesOf(tables);
      if (bytes(encode(detached)) <= TABLE_BYTES) item.tables = detached;
      else {
        check(notes);
        notes.push("Таблицы больше 64 КиБ. Результат сохранён без таблиц.");
      }
    }
    return freeze(item);
  }

  function selection(words, item) {
    const subset = wordList(words);
    check(subset.every(w => item?.words.includes(w)),
      "Выбор должен содержать только слова активного результата.");
    return subset;
  }

  // Only manual decisions live in the notebook. Automatic interests are a
  // projection of the surviving records, never a second, unerasable history.
  const levelOK = v => typeof v === "string" && (v === "" || /^[ABC][12]$/.test(v));
  const editionOK = v => typeof v === "string" && /^PG[1-9][0-9]{0,8}$/.test(v);
  const readerWord = w => w.replace(/’/g,"'");
  const emptyReader = () => ({enabled:true, level:"", known:[], read:[]});
  function readerSettings(value) {
    check(isObject(value) && Object.keys(value).length === 4 && typeof value.enabled === "boolean" &&
      levelOK(value.level) && Array.isArray(value.read) && value.read.every(editionOK));
    check(value.read.length <= 100, "Можно отметить до 100 прочитанных изданий.");
    check(Array.isArray(value.known) && value.known.length <= 200, "Можно отметить до 200 знакомых слов.");
    const known = wordList(value.known);
    check(known.every((w,i) => w === value.known[i]) && known.length === value.known.length &&
      new Set(value.read).size === value.read.length);
    return {enabled:value.enabled, level:value.level, known:[...new Set(known.map(readerWord))], read:[...value.read]};
  }
  const themes = {
    author_closest:"Стиль авторов", author_compare:"Сравнение авторов",
    author_vocab:"Лексика авторов", author_top_words:"Частотность", book_top_words:"Частотность",
    book_vocab:"Лексика книг", learning:"Изучение языка", learning_books:"Подбор книг",
    book_recommendation:"Подбор книг", book_readability:"Сложность текста",
    book_readability_compare:"Сложность текста", word_contexts:"Примеры употребления",
    word_timeline:"История языка", word_usage_reference:"Современная лексика",
    book_archaic:"Архаизмы", author_metadata:"Биографии", word_collocates:"Сочетаемость"
  };
  function isAuthorComparison(item) {
    // Older notebooks kept the intent on the item but saved an empty scope.
    return item?.intent === "author_compare" || item?.scope.intent === "author_compare";
  }
  function legacyReadingFollowup(item, question) {
    // Only the server can resolve catalogue names from a pre-3.0.4 question.
    // Never retransmit it for ordinary queries or once we have a saved scope.
    if (!question || item?.intent !== "author_compare" || item.action !== "query" ||
        Object.keys(item.scope).length || !item.question.trim() ||
        Array.from(item.question).length > 512 || item.question.trim() === question.trim()) return false;
    const tokens = question.toLowerCase().match(/[\p{L}\d]+/gu) || [];
    if (tokens.some(t => /^(?:сравни|слов|лексик|перев|частот|цитат|compare|word|vocab|translat|quot|frequen|pg\d)/u.test(t))) return false;
    return tokens.some(t => /^(?:книг[аиуе]?|роман[ыа]?|рассказ(?:ы|ов)?|(?:по|про)?читать|чтени[еяю]|читается|легче|проще|осилю|подойд[еёу]т|[abcавс][12]|books?|novels?|stories|read(?:ing)?|easier|readability|suitable)$/u.test(t));
  }
  function asksAboutBook(question) {
    // Match the book requests in planner/book_dialogue.py. Individual words
    // like "plot" and "summary" are also common vocabulary queries.
    const q = question.trim().toLowerCase().replace(/\s+/g, " ");
    if (/(?<![\p{L}\d])(?:слов[оа]?|выражение|идиома|говорит (?:автор|герой)|эта фраза|статья|речь|мы говорили|наш диалог|наш разговор|эти книги|обе книги|они|какие книги)(?![\p{L}\d])/u.test(q) ||
        /\b(?:these books|this phrase|this word|we talking|our conversation|this chat)\b/u.test(q) ||
        /^(?:(?:а|теперь|пожалуйста|please) )*(?:переведи|перевод|что значит|как часто|translate|what does|how often) /u.test(q)) return false;
    return /(?<![\p{L}\d])(?:о ч[её]м|про что|в ч[её]м сюжет|краткое содержание|аннотаци[юя]|кратко (?:перескажи|расскажи)|расскажи (?:мне )?сюжет|какой (?:у не[её] )?сюжет)(?![\p{L}\d])/u.test(q) ||
      /\b(?:plot summary|synopsis|summari[sz]e|what(?:['’]s| is) .{1,200} about)\b/u.test(q);
  }
  // Match a complete reply as in planner/dialogue_choices.py. Only the server
  // decides which choices are supported and what each one means.
  const numberWords = new Set((
    "ноль нуль zero один одна одно первый первая первое первого первую one first " +
    "два две второй вторая второе второго вторую two second три третий третья третье третьего третью three third " +
    "четыре четвертый четвертая четвертое четвертого четвертую four fourth пять пятый пятая пятое пятого пятую five fifth " +
    "шесть шестой шестая шестое шестого шестую six sixth семь седьмой седьмая седьмое seven seventh " +
    "восемь восьмой восьмая восьмое eight eighth девять девятый девятая девятое nine ninth десять десятый десятая десятое ten tenth"
  ).split(" "));
  function offerContext(item, question) {
    if (question.length > 120) return null;
    const pick = question.toLowerCase().replace(/ё/g,"е").replace(/’/g,"'").trim()
      .replace(/\s+/g," ").replace(/[ .!?…)]+$/u,"")
      .replace(/^(?:да|ок|хорошо|пожалуйста|yes|ok|okay|please),? /u,"")
      .replace(/^(?:я хочу|хочу|давай(?:те)?|выбираю|выбери|беру|покажи|мой выбор|i want|i choose|i pick|i'll take|i'd like|i would like|let's do|let's go with|go with|choose|select|pick|show me)[:,]? /u,"")
      .replace(/^(?:the )?(?:(?:вариант|пункт|опция|опцию|ответ|шаг|option|choice|item|step) )?(?:(?:номер|number|no\.) |[№#] ?)?/u,"")
      .replace(/,? (?:пожалуйста|please)$/u,"")
      .replace(/ (?:вариант|пункт|опцию|ответ|шаг|option|choice|item|step|one)$/u,"");
    if (!numberWords.has(pick) && !/^\d{1,3}(?:-?(?:й|я|е|ый|ой|ий|ая|ое)|st|nd|rd|th)?$/u.test(pick)) return null;
    // Structured offers need only the active scope. In particular, "покажи 1"
    // must not become a profile edit and send the reader's private marks.
    if (has(item.scope,"offers")) return {};
    if (item.action === "reader") return null;
    const tail = Array.from(item.answer_md.slice(-3200)).slice(-1600).join("");
    const text = tail.replace(/\*\*|__/g,"");
    if (!/(?:хотите|могу|выберите|дальше|следующие шаги|would you like|i can|i could|choose|next)[^:\n?]{0,64}[:?]\s*1[.)]\s+\S/iu.test(text)) return null;
    const context = {previous_answer:tail};
    if (item.intent === "book_lookup" && !Object.keys(item.scope).length &&
        Array.from(item.question).length <= 512 && asksAboutBook(item.question)) {
      context.previous_question = item.question;
    }
    return context;
  }
  function* editionRows(tables) {
    for (const t of tables || []) {
      const col = t.columns;
      const id = col.includes("pg_id") ? col.indexOf("pg_id") :
        /^top_books_by_(?:downloads|country|recency)$/.test(t.tool) ? col.indexOf("id") : -1;
      const title = col.findIndex(k => ["title","book","book_title"].includes(k));
      const author = col.indexOf("author");
      if (id >= 0 && title >= 0) for (const row of t.rows) {
        yield {id:row[id],title:row[title],author:row[author]};
      }
    }
  }
  function bookContext(item) {
    // Keep one catalogue entry per edition. Omit scores, reader matches,
    // original questions and all unrelated tables from the request.
    const books = new Map();
    const label = (s,limit) => typeof s === "string" && s.trim() &&
      !/[\x00-\x1f\x7f<>]/.test(s) && Array.from(s.trim()).length <= limit;
    const tables = item.tables?.filter(t =>
      /^(?:reader_books|author_readability|book_readability|top_books_by_(?:downloads|country|recency))$/.test(t.tool));
    for (const {id,title,author} of editionRows(tables)) {
      if (!editionOK(id) || books.has(id) || !label(title,200) || !label(author,140)) continue;
      books.set(id,{id,title:title.trim(),author:author.trim()});
      if (books.size === 20) break;
    }
    return [...books.values()];
  }
  function authorInfo(item) {
    if (!item || isAuthorComparison(item)) return null;
    const {scope} = item;
    const valid = s => typeof s === "string" && s.length <= 100 && /\p{L}/u.test(s)
      && /^[\p{L}\p{N}_ .(),’'-]+$/u.test(s);
    const author = {};
    if (valid(scope.author_name)) author.author_name = scope.author_name;
    if (valid(scope.author_label)) author.author_label = scope.author_label;
    const name = author.author_name || author.author_label;
    return name ? {...author, name} : null;
  }
  function requestedLevel(item) {
    if (item.intent !== "learning_books" || !levelOK(item.scope.cefr)) return "";
    const q = item.question.toUpperCase().replace(/А/g,"A").replace(/В/g,"B").replace(/С/g,"C");
    const bands = q.match(/(?<![\p{L}\d])[ABC][12](?![\p{L}\d])/gu);
    return bands && bands.every(b => b === item.scope.cefr) ? item.scope.cefr : "";
  }
  function projection(state) {
    const {enabled, level:chosenLevel, known, read} = state.reader || emptyReader();
    const interests = new Map(), editions = new Map(), topics = new Map();
    const words = new Set(), mastered = new Set(known);
    let inferredLevel = "", results = 0;
    function book(id, label, direct) {
      if (!editionOK(id)) return;
      const row = editions.get(id) || {id,title:id,count:0};
      if (typeof label === "string" && label.trim() && row.title === id) row.title = label.trim().slice(0,200);
      if (direct) row.count++;
      editions.set(id,row);
    }
    // Only a deliberate question about a book is a vote for it. Catalog
    // rows are available to mark as read but never train their own ranking.
    const addWord = word => {const w = readerWord(word); if (!mastered.has(w)) words.add(w);};
    if (enabled) for (const c of [...state.collections].reverse()) c.words.forEach(addWord);
    const saved = enabled ? new Set(state.collections.flatMap(c => c.words.map(readerWord))).size : 0;
    const byId = new Map(state.items.map(i => [i.id,i]));
    if (enabled) for (const item of [...state.items].reverse()) {
      const s = item.scope;
      for (const {id,title} of editionRows(item.tables)) book(id,title,false);
      if (item.action === "reader" || item.kind === "collection") continue;
      results++;
      if (!inferredLevel) inferredLevel = requestedLevel(item);
      const prev = byId.get(item.parent_id);
      const author = authorInfo(item), prior = authorInfo(prev);
      if (author && (!prev || prior?.name !== author.name)) {
        const key = author.name.toLowerCase();
        const entry = interests.get(key) || {...author,count:0};
        entry.count++;
        interests.set(key,entry);
      }
      book(s.book_id,s.book_title,prev?.scope.book_id !== s.book_id);
      if (!prev || prev.intent !== item.intent) {
        const name = has(themes,item.intent) ? themes[item.intent] : "";
        if (name) topics.set(name,{name,count:(topics.get(name)?.count || 0)+1});
      }
      // A table shown once is a learning signal, never proof of mastery.
      if (typeof s.word === "string" && s.word.length <= 100 &&
          /^[A-Za-zÀ-ÖØ-öø-ÿŒœŸ]+(?:['’\-][A-Za-zÀ-ÖØ-öø-ÿŒœŸ]+)*$/.test(s.word)) addWord(s.word.toLowerCase());
      item.words.forEach(addWord);
    }
    for (const id of read) book(id,id,false);
    const ranked = map => [...map.values()].sort((a,b) => b.count-a.count);
    return freeze({enabled,level:chosenLevel || inferredLevel,chosenLevel,inferredLevel,results,saved,
      authors:ranked(interests),books:ranked(editions),topics:ranked(topics),
      focus:[...words].slice(0,30),known:[...known],read:[...read]});
  }

  function profileOperation(profile, author, level = profile.level) {
    if (!profile.enabled || !level || !levelOK(level)) return null;
    const {read,known,focus} = profile;
    // Preserve each displayed spelling but match the scorer's Latin casefold.
    const seen = new Set();
    const unique = word => {
      const key = word.replace(/ß/g, "ss");
      if (seen.has(key)) return false;
      seen.add(key);
      return true;
    };
    const params = {cefr:level,read:[...read],known:known.filter(unique),focus:focus.filter(unique)};
    if (author) {
      if (author.author_name) params.author_name = author.author_name;
      if (author.author_label) params.author_label = author.author_label;
    }
    return {action:"reader",params};
  }

  // Keep explicit research tasks and arbitrary queries free of profile data.
  // The same grammar is used by both clients, including a return to an older card.
  function readerContext(state, question, active) {
    if (!question) return null;
    const q = question.trim().toLowerCase().replace(/[.!?]+$/, "").trim().replace(/\s+/g," ");
    const explicit = /^(?:(?:(?:подбери|посоветуй|порекомендуй|покажи|дай)(?: мне)? (?:книги|книгу|что почитать|подборку)|что (?:мне )?почитать|книги) (?:по (?:моему )?профилю|для меня)|(?:recommend books (?:for me|based on my profile)|my reading recommendations|подборка по профилю))$/u;
    const personal = /^(?:что (?:мне )?почитать(?: дальше)?|(?:посоветуй|порекомендуй|подбери) мне (?:книгу|книги)|what should i read(?: next)?)$/u;
    const direct = explicit.test(q);
    // A request about this pair stays on its branch, even with a preferred
    // author and level in the reader profile. Explicit profile requests win.
    if (!direct && isAuthorComparison(active)) return null;
    const branch = active?.action === "reader" && active.scope?.intent === "learning_books";
    const change = branch &&
      q.match(/^(?:(?:а|на|для|теперь|если|у меня|уровень|уровня|now|at|for|level|what about) )*([abcавс][12])$/u);
    // A conversational preposition alone is not a request to share reading marks.
    const byName = q.match(/^(?:(?:а|теперь|now) )*(?:у|by) ([\p{L}-]{2,50}(?: [\p{L}-]{2,30}){0,2})$/u);
    const authorEdit = byName &&
      !/^(?:меня|нас|тебя|вас|него|неё|нее|них|кого|какого|какой|the|a|an|my|your|any|what|how|which|whom|no)(?: |$)/u.test(byName[1]) &&
      (!byName[1].includes(" ") || /(?:^| )(?:\p{Lu}[\p{L}-]+ ){1,2}\p{Lu}[\p{L}-]+[.!?]*$/u.test(question.trim()));
    const edit = branch && !direct && (change || personal.test(q) ||
      /^(?:(?:а|теперь|только|первые|покажи|топ|top|only|first|show|the|now) )+[1-9]\d?(?: (?:книг[аиу]?|books?))?$/u.test(q) ||
      /^(?:(?:а|теперь|now) )*(?:без архаизмов|without archaic words)$/u.test(q) ||
      authorEdit);
    if (!direct && !edit && !personal.test(q)) return null;
    const profile = projection(state);
    const level = change ? change[1].toUpperCase().replace("А","A").replace("В","B").replace("С","C")
      : edit ? active.scope.cefr || profile.level : profile.level;
    if (!profile.enabled || !level) {
      if (!direct && (edit || !profile.enabled || !profile.results)) return null;
      return {version:1,source:null,action:"reader",params:{reason:profile.enabled ? "level" : "disabled"}};
    }
    // A branch explicitly opened for all authors has no default author.
    const author = edit ? authorInfo(active) :
      (!direct && authorInfo(active)) || profile.authors[0];
    const source = edit ? {id:active.id,scope:copyScope(active.scope),words:[]} : null;
    // A reader edit takes only the current reading filters, never the menu.
    if (source) delete source.scope.offers;
    const operation = profileOperation(profile,author,level);
    if (edit) operation.params.followup = true;
    return {version:1,source,...operation};
  }

  function decode(raw, remote = false) {
    if (raw === null) return blank();
    check(typeof raw === "string" && bytes(raw) <= MAX_BYTES);
    const parsed = JSON.parse(raw);
    check(isObject(parsed) && (remote || parsed.version === 1) &&
      Array.isArray(parsed.items) && parsed.items.length <= MAX_HISTORY &&
      Array.isArray(parsed.collections) && parsed.collections.length <= MAX_LISTS);
    const items = parsed.items.map(r => snapshot(r, r.question, r.answer_md, r.tables));
    const ids = new Set(items.map(r => r.id));
    check(ids.size === items.length);
    // A pruned parent may be absent. A future parent would imply a corrupt graph.
    for (const item of items) {
      ids.delete(item.id);
      check(!ids.has(item.parent_id));
    }
    const collections = parsed.collections.map(c => ({name: listName(c.name), words: wordList(c.words)}));
    check(new Set(collections.map(c => c.name)).size === collections.length);
    const activeId = parsed.activeId;
    const active = items.find(r => r.id === activeId);
    check(activeId === null || active);
    return {items,collections,activeId,selected:selection(parsed.selected,active),
      ...(has(parsed,"reader") ? {reader:readerSettings(parsed.reader)} : {})};
  }

  function pack(next, notes, remote) {
    // Budget the complete serialized record in UTF-8. Never shorten a snapshot
    // or remove a named list. Keep the active branch as long as possible.
    // The proxy also counts the surrounding {state, revision} POST envelope.
    const limit = remote ? MAX_BYTES - 64 : MAX_BYTES;
    const stored = remote ? next : {version: 1, revision: newId(), ...next};
    let raw = encode(stored);
    let remaining = bytes(raw);
    if (remaining <= limit && next.items.length <= MAX_HISTORY) return raw;
    const byId = new Map(next.items.map(item => [item.id, item]));
    const branch = new Set();
    for (let item = byId.get(next.activeId); item && !branch.has(item.id); item = byId.get(item.parent_id)) {
      branch.add(item.id);
    }
    const candidates = next.items.filter(r => r.id !== next.activeId)
      .sort((a, b) => Number(branch.has(a.id)) - Number(branch.has(b.id)));
    const removed = new Set();
    for (const r of candidates) {
      if (remaining <= limit && next.items.length - removed.size <= MAX_HISTORY) break;
      remaining -= bytes(encode(r)) + Number(next.items.length - removed.size > 1);
      removed.add(r.id);
    }
    check(remaining <= limit, "Результат не помещается в блокнот. Прежние записи сохранены.");
    next.items = next.items.filter(r => !removed.has(r.id));
    raw = encode({...stored, items: next.items});
    notes.push("Достигнут лимит истории. Удалено старых результатов — " + removed.size + ".");
    return raw;
  }

  // Each login owns its queue. Serialize writes against the acknowledged
  // revision and collapse newer edits while a request is in flight.
  function remoteQueue({save, revision, onExpired}, refresh) {
    check(typeof save === "function" && Number.isSafeInteger(revision) && revision >= 0);
    let pending = null, flight = null, failure = "", blocked = false, closed = false;

    function warn(event) {
      if (pending !== null) {
        event.preventDefault();
        event.returnValue = true;
      }
    }

    async function drain() {
      let expired = false;
      while (!closed && pending !== null) {
        const value = pending;
        try {
          const ack = await save(JSON.parse(value), revision);
          if (closed) break;
          if (!Number.isSafeInteger(ack?.revision) || ack.revision <= revision) {
            throw new Error("No new revision");
          }
          revision = ack.revision;
          failure = "";
          if (pending === value) pending = null;
        } catch (error) {
          if (closed) break;
          expired = error?.status === 401 || error?.status === 403;
          blocked = expired || error?.status === 409;
          if (expired) failure = "Сеанс завершён. Последние изменения не сохранены в аккаунте.";
          else if (blocked) failure = "Блокнот изменён в другой вкладке. Изменения здесь не сохранены. Скопируйте их перед перезагрузкой.";
          else failure = "Не удалось сохранить блокнот в аккаунте. Проверьте соединение и повторите сохранение.";
          break;
        }
      }
      flight = null;
      if (closed) return false;
      if (pending === null) win.removeEventListener?.("beforeunload", warn);
      refresh();
      if (expired && !closed) {
        try { Promise.resolve(onExpired?.()).catch(() => {}); }
        catch { /* The failure remains visible even without a login view. */ }
      }
      return pending === null && !closed;
    }

    function start() {
      if (!flight && !closed && !blocked && pending !== null) {
        flight = Promise.resolve().then(drain);
      }
    }

    return {
      get dirty() { return pending !== null; },
      get saving() { return !!flight; },
      get failure() { return failure; },
      get blocked() { return blocked; },
      enqueue(raw) {
        if (pending === null) win.addEventListener?.("beforeunload", warn);
        pending = raw;
        start();
      },
      flush() {
        if (closed || blocked) return Promise.resolve(false);
        if (pending === null) return Promise.resolve(true);
        if (!flight) {
          start();
          refresh();
        }
        return flight;
      },
      destroy() {
        closed = true;
        pending = null;
        win.removeEventListener?.("beforeunload", warn);
      },
    };
  }

  function model(key, account) {
    check(account || typeof key === "string" && key.length > 0);
    const listeners = new Set();
    let state, storage, lastRaw = null, writtenOver, disabled = "", closed = false;

    let messages = [];
    const remote = account && remoteQueue(account, () => publish(current(), messages));

    function publish(data, notes = []) {
      messages = notes;
      const notice = [...notes, disabled, remote?.failure].filter(Boolean).join(" ");
      state = freeze({...data, remote: !!remote, persistent: !disabled && !remote?.failure,
        dirty: remote?.dirty ?? false, saving: remote?.saving ?? false, blocked: remote?.blocked ?? false, notice});
      for (const listener of [...listeners]) {
        try { listener(state); } catch { /* One detached view cannot prevent the others updating. */ }
      }
    }

    function current() {
      const {items, collections, activeId, selected} = state;
      return {items,collections,activeId,selected,...(state.reader ? {reader:state.reader} : {})};
    }

    function load() {
      if (remote || disabled) return current();
      let raw;
      try { raw = storage.getItem(key); }
      catch {
        disabled = storageError;
        return current();
      }
      if (raw === lastRaw) return current();
      try {
        const fresh = decode(raw);
        // Another tab can add results without changing this tab's question
        // context. If its active item was removed, drop the selection too.
        fresh.activeId = fresh.items.some(i => i.id === state.activeId) ? state.activeId : null;
        fresh.selected = fresh.activeId ? state.selected : [];
        lastRaw = raw;
        writtenOver = undefined;
        return fresh;
      } catch {
        disabled = damaged;
        return current();
      }
    }

    function onStorage(event) {
      if (closed || disabled || (event.key !== null && event.key !== key)) return;
      if (event.storageArea && event.storageArea !== storage) return;
      const before = lastRaw;
      const sibling = writtenOver !== undefined && event.oldValue === writtenOver &&
        event.newValue !== lastRaw && event.newValue !== null;
      const next = load();
      if (before === lastRaw && !disabled) return;
      if (sibling && event.newValue === lastRaw) {
        // Independent writers started from one revision. Keep the losing
        // tab's own work in memory instead of silently discarding it.
        disabled = conflict;
        publish(current());
      } else {
        publish(next, disabled ? [] : ["Блокнот обновлён в другой вкладке."]);
      }
    }

    // Re-read before every edit, not only on storage events (which can
    // arrive late). Retry on a changed revision. Never clear a good value
    // to make room for a failing write.
    function mutate(edit) {
      if (closed) return false;
      for (let attempt = 0; attempt < 3; attempt++) {
        const base = load();
        const next = {...base, items: [...base.items], collections: [...base.collections]};
        const notes = [];
        let raw;
        try {
          if (edit(next, notes) === false) {
            // A keep response must not advance the account's revision.
            publish(base, notes);
            return true;
          }
          raw = pack(next, notes, remote);
          check(next.reader === base.reader || next.items.length === base.items.length,
            "Для настроек профиля не хватает места. Сохранённые результаты не удалены.");
        } catch (error) {
          publish(base, [error instanceof Invalid ? error.message : invalid]);
          return false;
        }
        if (remote) {
          if (!disabled) remote.enqueue(raw);
        } else if (!disabled) {
          try {
            if (storage.getItem(key) !== lastRaw) {
              if (attempt < 2) continue;
              disabled = conflict;
            } else {
              storage.setItem(key, raw);
              writtenOver = lastRaw;
              lastRaw = raw;
              if (storage.getItem(key) !== raw) disabled = conflict;
            }
          } catch { disabled = storageError; }
        }
        publish(next, notes);
        return true;
      }
      return false;
    }

    function addItem(next, item) {
      const previous = next.items.find(r => r.id === item.id);
      check(!previous || encode(previous) === encode(item),
        "Результат с таким идентификатором уже сохранён. Исходная запись не изменена.");
      if (!previous) {
        check(!next.items.some(r => r.parent_id === item.id));
        next.items.push(item);
      }
      next.activeId = item.id;
      next.selected = [];
    }

    function collection(next, name) {
      const normalized = listName(name);
      const row = next.collections.find(c => c.name === normalized);
      check(row, missing);
      return row;
    }

    function unchanged(row) {
      const previous = state.collections.find(c => c.name === row.name);
      check(previous && encode(previous.words) === encode(row.words),
        "Подборка изменилась в другой вкладке. Проверьте её перед повторным действием.");
    }

    let initial = blank();
    if (remote) {
      // Do not even read this browser's anonymous storage while signed in.
      if (account.state !== null) initial = decode(encode(account.state), true);
    } else {
      try {
        storage = win.localStorage;
        lastRaw = storage.getItem(key);
        try { initial = decode(lastRaw); }
        catch { disabled = damaged; }
      } catch { disabled = storageError; }
      win.addEventListener?.("storage", onStorage);
    }
    publish(initial);

    return Object.freeze({
      get: () => state,
      flush() {
        if (closed || disabled) return Promise.resolve(false);
        return remote ? remote.flush() : Promise.resolve(true);
      },
      subscribe(listener) {
        if (!closed) listeners.add(listener);
        return () => listeners.delete(listener);
      },
      destroy() {
        closed = true;
        listeners.clear();
        if (remote) {
          remote.destroy();
          publish(blank());
        } else win.removeEventListener?.("storage", onStorage);
      },
      reader: () => projection(state),
      readerRequest(author) {
        const p = projection(state);
        if (author !== undefined && author !== null) {
          author = p.authors.find(a => a.name === author.name);
          if (!author) return null;
        }
        return profileOperation(p, author === undefined ? p.authors[0] : author);
      },
      setReader(patch) {
        return mutate(next => {
          check(isObject(patch) && Object.keys(patch).every(k => k === "level" || k === "enabled"));
          next.reader = readerSettings({...emptyReader(),...next.reader,...patch});
        });
      },
      markRead(id, value) {
        return mutate(next => {
          check(editionOK(id) && typeof value === "boolean");
          const r = next.reader || emptyReader();
          const read = new Set(r.read);
          if (value) read.add(id); else read.delete(id);
          next.reader = readerSettings({...r,read:[...read]});
        });
      },
      markKnown(words, value) {
        return mutate(next => {
          check(typeof value === "boolean");
          const r = next.reader || emptyReader();
          const known = new Set(r.known);
          for (const w of wordList(words).map(readerWord)) {
            if (value) known.add(w); else known.delete(w);
          }
          next.reader = readerSettings({...r,known:[...known]});
        });
      },
      resetReader() {
        return mutate(next => {
          check(encode(next.reader) === encode(state.reader),
            "Профиль изменён в другой вкладке. Проверьте его перед сбросом.");
          next.reader = {...emptyReader(),enabled:false};
        });
      },
      context(question, operation) {
        const item = state.items.find(i => i.id === state.activeId);
        if (operation?.action === "reader") return {version:1,source:null,...operation};
        const offer = !operation && item && question && offerContext(item,question);
        const personal = !operation && !offer && readerContext(state,question,item);
        if (personal) return personal;
        const source = item ? {id: item.id, words: [...item.words], scope: copyScope(item.scope)} : null;
        if (offer) Object.assign(source,offer);
        else if (!operation && item && question) {
          if (legacyReadingFollowup(item, question)) source.compare_question = item.question;
          else if (["learning_books","book_recommendation","book_readability_compare"].includes(item.intent) &&
                   asksAboutBook(question)) {
            const books = bookContext(item);
            if (books.length) source.books = books;
          }
        }
        return {version: 1, source, selected: [...state.selected]};
      },
      commit(research, question, answer_md, tables) {
        return mutate((next, notes) => {
          check(isObject(research) && !research.partial && research.version === 1 && has(research, "result") &&
            (!has(research, "keep") || typeof research.keep === "boolean"));
          const result = research.result;
          if (result === null) {
            if (research.keep || next.activeId === null) return false;
            next.activeId = null;
            next.selected = [];
            return;
          }
          check(isObject(result) && ["scope", "words"].includes(result.kind));
          addItem(next, snapshot(result, question, answer_md,
            result.tables === undefined ? tables : result.tables, notes));
        });
      },
      activate(id) {
        return mutate(next => {
          check(id === null || next.items.some(i => i.id === id), missing);
          next.activeId = id;
          next.selected = [];
        });
      },
      select(words) {
        return mutate(next => {
          next.selected = selection(words, next.items.find(i => i.id === next.activeId));
        });
      },
      save(name, words) {
        return mutate(next => {
          const title = listName(name);
          const index = next.collections.findIndex(c => c.name === title);
          const incoming = wordList(words);
          if (index < 0) {
            check(!state.collections.some(c => c.name === title), missing);
            check(next.collections.length < MAX_LISTS, "Достигнут лимит в 50 подборок.");
            next.collections.push({name: title, words: incoming});
          } else {
            const existing = next.collections[index];
            next.collections[index] = {name: title, words: wordList([...existing.words, ...incoming])};
          }
        });
      },
      remove(name, words) {
        return mutate(next => {
          const row = collection(next, name);
          const index = next.collections.indexOf(row);
          if (words === undefined) {
            unchanged(row);
            next.collections.splice(index, 1);
          } else {
            const removed = new Set(wordList(words));
            next.collections[index] = {name: row.name, words: row.words.filter(w => !removed.has(w))};
          }
        });
      },
      rename(name, newName) {
        return mutate(next => {
          const row = collection(next, name);
          unchanged(row);
          const title = listName(newName);
          check(!next.collections.some(c => c !== row && c.name === title),
            "Подборка с таким названием уже существует.");
          next.collections[next.collections.indexOf(row)] = {name: title, words: row.words};
        });
      },
      open(name) {
        return mutate(next => {
          const row = collection(next, name);
          check(row.words.length, "В подборке пока нет слов.");
          addItem(next, snapshot({id: newId(), parent_id: null, kind: "collection", intent: "collection",
            action: "open", scope: {}, words: row.words}, row.name, ""));
        });
      },
      clear() {
        return mutate((next, notes) => {
          const seen = new Set(state.items.map(r => r.id));
          next.items = next.items.filter(r => !seen.has(r.id));
          if (next.items.length) notes.push("Сохранены новые результаты из другой вкладки.");
          next.activeId = null;
          next.selected = [];
        });
      },
    });
  }

  win.WCNotebook = Object.freeze({
    create: ({key}) => model(key, null),
    remote: account => model(null, account),
  });
})(window);
