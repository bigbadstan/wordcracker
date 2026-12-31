/* Shared by the standalone chat and the React client. No network or storage here. */
(() => {
  "use strict";

  const paths = {
    notebook: "M6 3h13a1 1 0 0 1 1 1v16a1 1 0 0 1-1 1H6a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2M8 3v18M12 8h4M12 12h3",
    history: "M3 10a9 9 0 1 1 2 8M3 4v6h6m3-3v5l3 2",
    folder: "M3 6a2 2 0 0 1 2-2h5l2 3h7a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2ZM3 10h18",
    up: "m6 15 6-6 6 6", down: "m6 9 6 6 6-6", back: "m10 6-6 6 6 6m-6-6h16",
    close: "M6 6l12 12M6 18 18 6", plus: "M5 12h14M12 5v14", check: "m4 12 5 5L20 6",
    read: "M4 5q4-2 8 1 4-3 8-1v14q-4-2-8 1-4-3-8-1ZM12 6v14",
    branch: "M6 3v14m0 0a2 2 0 1 0 0 4 2 2 0 1 0 0-4M6 14c0-6 12 1 12-6m0 0a2 2 0 1 1 0-4 2 2 0 1 1 0 4",
    chart: "M5 20V10m7 10V4m7 16v-7", trend: "M3 18 10 9l4 4 7-8m-6 0h6v6",
    quote: "M4 7h6v6l-5 5 2-5H4Zm10 0h6v6l-5 5 2-5h-3Z",
    compare: "M5 6h14M9 2 5 6l4 4m10 8H5m10-4 4 4-4 4",
    arrow: "M4 12h16m-6-6 6 6-6 6",
    edit: "M4 20l4-1L20 7l-3-3L5 16Zm10-13 3 3",
    account: "M12 3a4 4 0 1 0 0 8 4 4 0 1 0 0-8M4 21a8 7 0 0 1 16 0",
    reader: "M15 6a3 3 0 1 1-6 0 3 3 0 0 1 6 0M3 10q5 0 9 3 4-3 9-3v9q-5 0-9 3-4-3-9-3ZM12 13v9",
    words: "M3 5h18v12H9l-4 4v-4H3ZM7 9h10M7 13h6",
    device: "M3 5h18v12H3Zm6 16h6m-3-4v4",
  };
  const labels = {
    usage: "Частота сейчас", common: "Только частые", period: "По годам",
    examples: "Примеры", compare: "Сравнить у авторов", translate: "Перевод", level: "Уровень CEFR",
  };
  const parts = {ADJ: "Прилагательные", NOUN: "Существительные", VERB: "Глаголы", ADV: "Наречия"};
  const noun = n => n % 10 === 1 && n % 100 !== 11 ? "слово"
    : [2, 3, 4].includes(n % 10) && ![12, 13, 14].includes(n % 100) ? "слова" : "слов";
  const count = n => n + " " + noun(n);
  const limit = action => ["level", "translate"].includes(action) ? 30 : 50;

  function node(tag, css, text) {
    const element = document.createElement(tag);
    if (css) element.className = css;
    if (text != null) element.textContent = text;
    return element;
  }

  function icon(name) {
    const ns = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(ns, "svg");
    svg.setAttribute("viewBox", "0 0 24 24");
    svg.setAttribute("aria-hidden", "true");
    const path = document.createElementNS(ns, "path");
    path.setAttribute("d", paths[name]);
    svg.append(path);
    return svg;
  }

  function button(label, click, css = "", glyph = "") {
    const b = node("button", css);
    b.type = "button";
    if (glyph) b.append(icon(glyph));
    b.append(node("span", null, label));
    b.addEventListener("click", click);
    return b;
  }

  function symbol(label, click, glyph) {
    const b = button(label, click, "wr-symbol", glyph);
    b.title = label;
    return b;
  }

  const validAuthor = name => typeof name === "string" && name.length <= 96 &&
    /^[\p{L} .,'’\-]+$/u.test(name) && /\p{L}/u.test(name);
  function formAuthor(scope) {
    return [scope?.author_name, scope?.author_label].find(validAuthor)?.trim() || "";
  }

  function description(item) {
    const s = item.scope || {};
    const tags = [];
    if (labels[item.action]) tags.push(labels[item.action]);
    if (item.action === "reader") tags.push("По профилю");
    if (item.kind === "collection") tags.push("Подборка");
    // Literal catalogue names may contain parentheses disallowed in the search form.
    if (s.intent === "author_compare" && Array.isArray(s.authors)) tags.push(...s.authors);
    else if (s.author_name || s.author_label) tags.push(s.author_name || s.author_label);
    if (s.book_title || s.book_id) tags.push([s.book_title, s.book_id].filter(Boolean).join(" · "));
    if (s.word) tags.push(s.word);
    if (Array.isArray(s.pos_filter)) tags.push(...s.pos_filter.map(p => parts[p] || p));
    if (s.cefr || s.level) tags.push(s.cefr || s.level);
    if (s.country) tags.push("Страна автора " + s.country);
    if (s.lang_hint) tags.push("Язык " + s.lang_hint);
    if (s.exclude_archaic) tags.push("Без архаизмов");
    if (s.top_metric) tags.push({books:"По числу книг", downloads:"По скачиваниям",
      tokens:"По объёму текста"}[s.top_metric]);
    if (s.ngram) tags.push(["", "Отдельные слова", "Биграммы", "Триграммы"][s.ngram]);
    if (s.year_from || s.year_to) tags.push((s.year_from || "…") + "–" + (s.year_to || "…"));
    if (s.top_n) tags.push("До " + s.top_n);
    return [...new Set(tags.filter(t => typeof t === "string"))];
  }

  function mount(element, {model, send, render, theme}) {
    const root = node("section", "wc-research");
    root.setAttribute("aria-label", "Исследование");
    root.dataset.theme = theme === "dark" ? "dark" : "light";
    root.dataset.layout = document.getElementById("log") ? "chat" : "page";
    const panel = node("div", "wr-panel");
    const status = node("div", "wr-status");
    status.setAttribute("role", "status");
    const modal = node("dialog", "wr-dialog");
    root.append(panel, status, modal);
    element.append(root);

    let state = model.get();
    let locked = false, expanded = !!state.activeId, folded = false, more = false;
    let message = "", disposePreview, modalStatus, refreshReader, anchor = -1;
    const active = () => state.items.find(item => item.id === state.activeId);
    const itemNo = id => state.items.findIndex(item => item.id === id) + 1;
    const source = item => item.question || labels[item.action] || "Результат";
    const hasPreview = item => item.answer_md || item.tables?.length;
    const chosen = () => state.selected.length ? state.selected : active()?.words || [];
    const storage = () => state.remote
      ? state.persistent === false ? "Сохранение в аккаунте приостановлено" : "В аккаунте Wordcracker"
      : state.persistent === false ? "До закрытия вкладки" : "Только в этом браузере";
    const storageHelp = () => state.remote
      ? "Результаты, выбор слов и подборки связаны с аккаунтом Wordcracker. Google используется только для входа."
      : state.persistent === false ? "Изменения останутся в этой вкладке до её закрытия."
      : "Результаты, выбор слов и подборки хранятся только в этом браузере.";

    function announce(text = "") {
      message = text;
      status.textContent = text || state.notice || "";
      if (modal.open && modalStatus) modalStatus.textContent = status.textContent;
    }

    function releasePreview() {
      if (typeof disposePreview === "function") disposePreview();
      disposePreview = null;
    }

    function close() {
      refreshReader = null;
      const returnToReader = modal.open && !!modal.querySelector(".wr-reader");
      if (modal.open) modal.close();
      releasePreview();
      modal.replaceChildren();
      modalStatus = null;
      if (returnToReader) panel.querySelector(".wr-reader-open")?.focus({preventScroll:true});
    }
    modal.addEventListener("cancel", event => { event.preventDefault(); close(); });
    modal.addEventListener("click", event => {
      if (event.target !== modal) return;
      const box = modal.getBoundingClientRect();
      if (event.clientX < box.left || event.clientX > box.right ||
          event.clientY < box.top || event.clientY > box.bottom) close();
    });

    function open(title, build, back, wide = false) {
      if (locked) return;
      refreshReader = null;
      releasePreview();
      modal.classList.toggle("wr-wide", wide);
      modal.setAttribute("aria-label", title);
      const top = node("div", "wr-dialog-head");
      const heading = node("h2", null, title);
      heading.tabIndex = -1;
      if (back) top.append(symbol("Назад", back, "back"));
      top.append(heading, symbol("Закрыть", close, "close"));
      const body = node("div", "wr-content");
      modalStatus = node("div", "wr-status");
      modalStatus.setAttribute("role", "status");
      modal.replaceChildren(top, body, modalStatus);
      build(body);
      if (!modal.open) modal.showModal();
      (body.querySelector("[autofocus]") || heading).focus({preventScroll: true});
      body.scrollTop = 0;
    }

    function change(fn, text, dismiss = false) {
      if (locked) return false;
      if (fn() === false) {
        announce(state.notice || "Не удалось сохранить изменения.");
        return false;
      }
      if (dismiss) close();
      announce(state.notice || text);
      return true;
    }

    function activate(item) {
      if (item.id === state.activeId) return close();
      folded = false;
      expanded = true;
      change(() => model.activate(item.id), "Выбран результат № " + itemNo(item.id), true);
    }

    function preview(item, back) {
      open("Ответ № " + itemNo(item.id), body => {
        const lead = node("div", "wr-row");
        lead.append(node("strong", "wr-grow", source(item)));
        if (item.id !== state.activeId)
          lead.append(button("Продолжить отсюда", () => activate(item), "wr-primary", "branch"));
        body.append(lead);
        if (item.answer_md) {
          const page = node("div", "wr-preview");
          body.append(page);
          if (render) disposePreview = render(page, item.answer_md);
          else page.textContent = item.answer_md;
        }
        if (item.tables?.length) {
          const data = node("details", "wr-preview");
          data.append(node("summary", null, "Исходные таблицы · " + item.tables.length));
          data.ontoggle = () => {
            if (!data.open || data.childElementCount > 1) return;
            for (const result of item.tables) {
              const table = node("table");
              table.createCaption().textContent = result.tool;
              const head = table.createTHead().insertRow();
              for (const title of result.columns) head.append(node("th", null, title));
              const section = table.createTBody();
              for (const row of result.rows) {
                const line = section.insertRow();
                for (const cell of row) line.insertCell().textContent = cell ?? "—";
              }
              data.append(table);
            }
          };
          data.open = !item.answer_md;
          body.append(data);
        }
      }, back, true);
    }

    function history() {
      open("Результаты", body => {
        body.append(node("p", null, "Выберите результат, чтобы продолжить с этого шага. " + storageHelp()));
        const list = node("div", "wr-list");
        if (state.items.length > 8) {
          const search = field(body, "Поиск по запросам", "Название, автор или слово");
          search.type = "search";
          search.autofocus = true;
          search.oninput = () => {
            const q = search.value.trim().toLowerCase();
            for (const row of list.children) row.hidden = !row.textContent.toLowerCase().includes(q);
          };
        }
        for (const item of [...state.items].reverse()) {
          const row = node("div", "wr-entry");
          const pick = button(source(item), () => activate(item), "wr-pick");
          const parent = itemNo(item.parent_id);
          const info = ["№ " + itemNo(item.id), parent && "из № " + parent,
                        item.words.length && count(item.words.length), ...description(item)];
          pick.append(node("small", null, info.filter(Boolean).join(" · ")));
          if (item.id === state.activeId) pick.setAttribute("aria-current", "true");
          row.append(pick);
          if (hasPreview(item)) row.append(button("Ответ", () => preview(item, history), "wr-subtle", "read"));
          list.append(row);
        }
        body.append(list);
        body.append(button("Очистить результаты", () => confirmAction("Очистить результаты?",
          "Подборки останутся. Продолжить от прошлых результатов больше не получится.",
          "Очистить", () => model.clear(), history), "wr-danger"));
      });
    }

    function confirmAction(title, text, label, callback, back) {
      open(title, body => {
        body.append(node("p", null, text));
        const row = node("div", "wr-row");
        row.append(button("Отмена", back),
                   button(label, () => change(callback, "Готово", true), "wr-danger"));
        body.append(row);
      }, back);
    }

    function field(parent, label, placeholder = "") {
      const wrap = node("label", "wr-field");
      const input = node("input");
      input.placeholder = placeholder;
      input.maxLength = 80;
      wrap.append(node("span", null, label), input);
      parent.append(wrap);
      return input;
    }

    function form(body, submit) {
      const f = node("form", "wr-form");
      f.onsubmit = e => {
        e.preventDefault();
        if (!locked) submit();
      };
      body.append(f);
      return f;
    }

    function submitButton(parent, label) {
      const b = node("button", "wr-primary", label);
      b.type = "submit";
      parent.append(b);
    }

    function collections(words) {
      const adding = Array.isArray(words) && words.length > 0;
      open(adding ? "В подборку · " + count(words.length) : "Подборки", body => {
        body.append(node("p", null, storageHelp() + " Очистка результатов не затрагивает подборки."));
        const save = name => change(() => model.save(name, adding ? words : []),
          "Подборка «" + name + "» сохранена.", adding);
        const f = form(body, () => {
          const name = title.value.trim();
          if (!name) return announce("Укажите название подборки.");
          if (state.collections.some(c => c.name === name))
            return announce("Такая подборка уже есть. Выберите её в списке.");
          if (save(name) && !adding) collections();
        });
        const title = field(f, "Новая подборка", "Например, «К следующему уроку»");
        title.required = true;
        title.autofocus = adding || !state.collections.length;
        submitButton(f, adding ? "Создать и добавить" : "Создать");
        const list = node("div", "wr-list");
        for (const c of state.collections) {
          const row = node("div", "wr-entry");
          const pick = button(c.name, () => {
            if (adding) return save(c.name);
            folded = false;
            expanded = true;
            change(() => model.open(c.name), "Открыта подборка «" + c.name + "».", true);
          }, "wr-pick");
          pick.append(node("small", null, count(c.words.length)));
          pick.dataset.collection = c.name;
          pick.disabled = !adding && !c.words.length;
          const cmd = button(adding ? "Добавить" : "Открыть", () => pick.click(), "wr-subtle", adding ? "plus" : "arrow");
          cmd.disabled = pick.disabled;
          row.append(pick, cmd);
          if (!adding) row.append(symbol("Изменить подборку «" + c.name + "»", () => edit(c), "edit"));
          list.append(row);
        }
        body.append(list);
      });
    }

    function edit(c) {
      const remove = new Set();
      const current = () => {
        const fresh = state.collections.find(row => row.name === c.name);
        return fresh && fresh.words.join("\n") === c.words.join("\n");
      };
      open("Изменить подборку", body => {
        const f = form(body, () => {
          if (!current()) return announce("Подборка изменилась. Откройте её заново.");
          const next = name.value.trim();
          if (!next) return announce("Укажите название подборки.");
          if (next !== c.name && !change(() => model.rename(c.name, next), "Название изменено.")) return;
          if (remove.size && !change(() => model.remove(next, [...remove]), "Слова удалены.")) return;
          collections();
        });
        const name = field(f, "Название");
        name.value = c.name;
        name.required = true;
        if (c.words.length) {
          f.append(node("p", "wr-full", "Отметьте слова, которые нужно убрать из подборки."));
          const group = node("div", "wr-chips wr-full wr-remove");
          for (const w of c.words) {
            const chip = button(w, () => {
              if (remove.has(w)) remove.delete(w);
              else remove.add(w);
              chip.setAttribute("aria-pressed", String(remove.has(w)));
              announce(remove.size ? "Будет удалено " + count(remove.size) : "");
            }, "wr-chip");
            chip.setAttribute("aria-pressed", "false");
            group.append(chip);
          }
          f.append(group);
        }
        submitButton(f, "Сохранить");
        body.append(button("Удалить подборку", () => confirmAction("Удалить подборку?",
          "«" + c.name + "» · " + count(c.words.length) + ". Отменить удаление нельзя.",
          "Удалить", () => !!current() && model.remove(c.name), () => edit(c)), "wr-danger"));
      }, () => collections());
    }

    // Profile controls write through the same notebook as both clients.
    // Filter choices and UI state live only for this open dialog.
    function reader() {
      let preferred, last, wordOrder = [], bookOrder = [], search = "", shown = 30;
      const parts = {words:true, books:true, help:false};
      const selectedWords = () => [...new Set(state.selected.map(word => word.replace(/’/g, "'")))];
      const test = (el, id) => {
        el.dataset.testid = "reader-" + id;
        return el;
      };
      const preserve = (order, values) => {
        const remaining = new Set(values);
        return [...order.filter(key => remaining.delete(key)), ...remaining];
      };
      const select = (label, id, items, value) => {
        const wrap = node("label", "wr-field");
        const input = test(node("select"), id);
        for (const [key, title] of items) {
          const option = node("option", null, title);
          option.value = key;
          input.append(option);
        }
        input.value = value;
        wrap.append(node("span", null, label), input);
        return wrap;
      };
      const section = (id, glyph, label, detail) => {
        const group = test(node("details", "wr-reader-section wr-reader-group-" + id), id);
        const header = node("summary");
        header.append(icon(glyph), node("strong", null, label), node("small", null, detail), icon("down"));
        group.append(header);
        group.open = parts[id];
        group.ontoggle = () => { if (group.isConnected) parts[id] = group.open; };
        return group;
      };

      function confirmReader(reset) {
        const back = () => show();
        open(reset ? "Сбросить профиль?" : "Отключить профиль?", body => {
          body.append(node("p", null, reset
            ? "Ручной уровень и все отметки знакомых слов и прочитанных книг будут удалены. Профиль отключится. История и подборки останутся."
            : "Подбор по профилю отключится. Автоматические подсказки скроются. Ручной уровень, отметки, история и подборки сохранятся."));
          const row = node("div", "wr-row");
          row.append(button("Отмена", back), test(button(reset ? "Сбросить" : "Отключить", () => {
            if (!change(() => reset ? model.resetReader() : model.setReader({enabled:false}), "")) return;
            preferred = undefined;
            search = "";
            shown = 30;
            show();
            announce(state.notice || (reset ? "Профиль сброшен и отключён." : "Профиль отключён."));
          }, "wr-danger"), "confirm"));
          body.append(row);
        }, back);
      }

      function suggestions(r) {
        const card = node("div", "wr-reader-suggest");
        if (!r.enabled) {
          card.append(node("strong", null, "Профиль отключён"),
            node("p", null, "Включите профиль, чтобы подбирать книги по уровню и интересам. История и подборки доступны отдельно."),
            test(button("Включить профиль", () => change(() => model.setReader({enabled:true}),
              "Профиль включён."), "wr-primary", "reader"), "enabled"));
          return card;
        }
        const level = select("Уровень CEFR", "level", [
          ["", r.inferredLevel ? "Авто · " + r.inferredLevel : "Авто"],
          ...["A1","A2","B1","B2","C1","C2"].map(v => [v,v])
        ], r.chosenLevel);
        const levels = level.querySelector("select");
        levels.onchange = () => {
          if (!change(() => model.setReader({level:levels.value}), "Уровень обновлён."))
            levels.value = model.reader().chosenLevel;
        };
        if (preferred === undefined) preferred = r.authors[0]?.name || "";
        if (!r.authors.some(a => a.name === preferred)) preferred = "";
        const authors = select("Автор", "author", [
          ["", "Любой автор"], ...r.authors.map(a => [a.name, a.name + " · " + a.count])
        ], preferred);
        const names = authors.querySelector("select");
        names.onchange = () => { preferred = names.value; };
        const recommend = test(button("Подобрать книги", () => {
          if (locked) return;
          const fresh = model.reader();
          const target = fresh.authors.find(a => a.name === names.value) || null;
          if (names.value && !target) return announce("Список авторов изменился. Выберите автора ещё раз.");
          const op = model.readerRequest(target);
          if (!op) return announce("Включите профиль и выберите уровень CEFR.");
          close();
          announce();
          send("Подбери книги по моему профилю" + (target ? " · " + target.name : ""), op.action, op.params);
        }, "wr-primary", "arrow"), "recommend");
        recommend.disabled = !r.level;
        const controls = node("div", "wr-reader-controls");
        controls.append(level, authors, recommend);
        const hint = !r.level ? "Выберите уровень, чтобы получить рекомендации."
          : r.chosenLevel ? "Уровень задан вручную. «Авто» использует историю запросов."
          : r.level + " — из последнего запроса на подбор книг.";
        card.append(controls, node("p", null, hint));
        return card;
      }

      function vocabulary(r, selected) {
        const known = new Set(r.known);
        const group = section("words", "words", "Слова", "Знаю · " + known.size);
        const list = node("div", "wr-reader-items");
        list.setAttribute("role", "group");
        list.setAttribute("aria-label", "Знакомые слова");
        wordOrder = preserve(wordOrder, [...selected, ...r.focus, ...known]);
        const line = node("div", "wr-row wr-reader-legend");
        if (selected.length) {
          const all = selected.every(w => known.has(w));
          const bulk = button((all ? "Снять отметки" : "Знаю выбранные") + " · " + selected.length, () => {
            if (selectedWords().join("\n") !== selected.join("\n")) return announce("Выбор изменился.");
            change(() => model.markKnown(selected, !all), all ? "Отметки сняты." : "Выбранные слова отмечены знакомыми.");
          }, "wr-save", all ? "close" : "check");
          line.append(test(bulk, "known-selected"));
        }
        line.append(node("p", null, wordOrder.length ? "Нажмите на знакомые слова."
          : r.enabled ? "Выделите слова в результатах или сохраните подборку." : "Нет знакомых слов."));
        group.append(line);
        for (const word of wordOrder) {
          const marked = known.has(word);
          const chip = test(button(word, () => change(() => model.markKnown([word], !marked),
            marked ? "Отметка снята." : "Слово отмечено знакомым."), "wr-chip", marked ? "check" : ""), "word");
          chip.setAttribute("aria-pressed", String(marked));
          chip.dataset.readerWord = word;
          list.append(chip);
        }
        if (wordOrder.length) group.append(list);
        return group;
      }

      function library(r) {
        const read = new Set(r.read);
        const books = new Map(r.books.map(b => [b.id, b]));
        const group = section("books", "read", "Книги", "Прочитано · " + read.size);
        const list = node("div", "wr-reader-items wr-reader-books");
        if (!bookOrder.length && active()?.action === "reader") {
          for (const t of active().tables || []) {
            const index = t.columns.findIndex(c => c === "pg_id" || c === "id");
            if (index >= 0) for (const row of t.rows) {
              if (books.has(row[index])) bookOrder.push(row[index]);
            }
          }
        }
        bookOrder = preserve(bookOrder, [...books.keys(), ...read]);
        if (!bookOrder.length) {
          group.append(node("p", null, r.enabled ? "Здесь появятся книги из запросов и рекомендаций." : "Нет прочитанных книг."));
          return group;
        }
        function entry(id) {
          const book = books.get(id);
          const marked = read.has(id);
          const title = book?.title || id;
          const line = node("div", "wr-entry");
          const text = node("div", "wr-grow");
          const meta = [title !== id && id, book?.count ? "Запросов · " + book.count : title !== id && "Из таблицы"];
          text.append(node("strong", null, title), node("small", null, meta.filter(Boolean).join(" · ")));
          const mark = test(button(marked ? "Прочитано" : "Отметить", () =>
            change(() => model.markRead(id, !marked), marked ? "Отметка снята." : "Книга отмечена прочитанной."),
          marked ? "wr-save" : "", marked ? "check" : ""), "book");
          mark.dataset.readerBook = id;
          mark.setAttribute("aria-pressed", String(marked));
          mark.setAttribute("aria-label", (marked ? "Прочитано · " : "Отметить прочитанной · ") + title);
          line.append(text, mark);
          return line;
        }
        function display() {
          const q = search.toLowerCase().trim();
          const matches = q ? bookOrder.filter(id =>
            (id + " " + (books.get(id)?.title || "")).toLowerCase().includes(q)) : bookOrder;
          list.replaceChildren(...matches.slice(0, shown).map(entry));
          if (!matches.length) list.append(node("p", null, "Книг по этому запросу нет."));
          if (matches.length > shown) {
            list.append(test(button("Показать ещё · " + (matches.length - shown), () => {
              const start = shown;
              shown += 30;
              display();
              list.children[start].querySelector("button").focus();
            }, "wr-subtle", "down"), "more"));
          }
        }
        if (bookOrder.length > 8) {
          const input = test(field(group, "Поиск книг", "Название или номер PG"), "search");
          input.type = "search";
          input.value = search;
          input.oninput = () => {
            search = input.value;
            shown = 30;
            display();
            list.scrollTop = 0;
          };
        } else {
          search = "";
        }
        display();
        group.append(list);
        return group;
      }

      function show() {
        open("Профиль читателя", body => {
          body.classList.add("wr-reader");
          last = null;
          refreshReader = () => {
            const r = model.reader();
            const selected = r.enabled ? selectedWords() : [];
            // A remote acknowledgement must not reset a filter, collapse
            // a section or interrupt keyboard input in a native select.
            const signature = JSON.stringify([r, selected, storage()]);
            if (signature === last) return;
            last = signature;
            const focus = body.contains(document.activeElement) ? document.activeElement : null;
            const top = body.scrollTop;
            const scroll = [...body.querySelectorAll(".wr-reader-items")].map(el => [el.parentNode.dataset.testid, el.scrollTop]);
            const help = section("help", "notebook", "Откуда данные", "");
            help.append(node("p", null, "Автоуровень берётся из последнего запроса с уровнем CEFR для подбора книг. Это не оценка ваших знаний."),
              node("p", null, "Темы и авторы отражают отдельные запросы. Повторные действия с результатом не увеличивают счётчик. В списке книг есть и издания из таблиц."),
              node("p", null, "Для изучения показываем до 30 слов сначала из подборок, затем из разбора лексики. В рекомендациях считаем точные совпадения во фрагменте книги."),
              node("p", null, "Только вы отмечаете знакомые слова и прочитанные книги. Можно отметить до 200 слов и 100 книг. " + storageHelp()));
            body.replaceChildren(suggestions(r));
            if (r.enabled) {
              const interests = node("div", "wr-reader-interests");
              if (r.topics.length) {
                interests.append(node("strong", null, "Темы"));
                for (const t of r.topics) interests.append(node("span", null, t.name + " · " + t.count));
              }
              if (r.results || r.saved)
                help.querySelector("summary small").textContent = "Результатов · " + r.results + " / Слов в подборках · " + r.saved;
              if (interests.childElementCount) body.append(interests);
            }
            const words = vocabulary(r, selected);
            const books = library(r);
            if (active()?.action === "reader" && !selected.length) body.append(books, words);
            else body.append(words, books);
            const footer = node("div", "wr-row wr-reader-footer");
            footer.append(node("small", "wr-grow", storage()));
            if (r.enabled)
              footer.append(test(button("Отключить", () => confirmReader(false), "wr-subtle"), "enabled"));
            footer.append(test(button("Сбросить", () => confirmReader(true), "wr-danger"), "reset"));
            body.append(help, footer);
            if (focus?.dataset.testid) {
              const target = [...body.querySelectorAll("select, button, input")].find(el =>
                el.dataset.testid === focus.dataset.testid && el.dataset.readerWord === focus.dataset.readerWord &&
                el.dataset.readerBook === focus.dataset.readerBook);
              target?.focus({preventScroll:true});
              if (target?.type === "search") target.setSelectionRange(focus.selectionStart, focus.selectionEnd);
            }
            for (const [key, y] of scroll) {
              const list = body.querySelector('[data-testid="' + key + '"] .wr-reader-items');
              if (list) list.scrollTop = y;
            }
            body.scrollTop = top;
          };
          refreshReader();
        });
        announce();
      }
      show();
    }

    function request(action) {
      const item = active();
      const words = chosen();
      if (locked || !item || !words.length) return;
      if (words.length > limit(action)) return announce("Выберите не более " + limit(action) + " слов.");
      if (["level", "translate", "compare", "examples"].includes(action) && words.some(w => w.length > 64))
        return announce("Для этого действия выберите слова не длиннее 64 символов.");
      const run = (question, params = {}) => {
        if (item.id !== state.activeId || words.join("\n") !== chosen().join("\n"))
          return announce("Выбор изменился. Откройте действие ещё раз.");
        close();
        announce("");
        send(question, action, params);
      };
      const target = count(words.length);
      const simple = {
        usage: "Как часто встречаются выбранные слова сейчас?",
        common: "Оставь только частые слова из выбранных.",
        translate: "Переведи выбранные слова на русский.",
        level: "Оцени уровень CEFR для выбранных слов.",
      };
      if (simple[action]) return run(simple[action]);
      open(labels[action] + " · " + target, body => {
        const examples = action === "examples";
        if (action === "period") {
          const f = form(body, () => {
            const year_from = start.valueAsNumber, year_to = end.valueAsNumber;
            if (year_from > year_to) return announce("Начальный год должен быть не позже конечного.");
            const params = {year_from, year_to};
            if (published.checked) params.basis = "pub_year";
            const scope = published.checked ? " по году издания" : "";
            run("Покажи частоты выбранных слов" + scope + " за " + year_from + "–" + year_to + " годы.", params);
          });
          const start = field(f, "С года"), end = field(f, "По год");
          for (const input of [start, end]) {
            input.type = "number";
            input.min = "1000";
            input.max = "2099";
            input.required = true;
          }
          start.autofocus = true;
          start.value = item.scope?.year_from ?? 2000;
          end.value = item.scope?.year_to ?? 2024;
          submitButton(f, "Показать");
          const checkbox = node("label", "wr-row wr-full");
          const published = node("input");
          published.type = "checkbox";
          checkbox.append(published, node("span", null, "Только с известным годом издания"));
          f.append(checkbox);
          body.append(node("p", null, "Годы от 1000 до 2099 включительно. По умолчанию учитываются и книги с приблизительной датой."));
          return;
        }
        const f = form(body, () => {
          const a = first.value.trim(), b = second.value.trim();
          if ((a && !validAuthor(a)) || (!examples && b && !validAuthor(b)))
            return announce("Введите имя или фамилию автора без цифр и специальных символов.");
          if (examples) {
            if (a && b) return announce("Укажите автора или издание, только одно из двух.");
            const pg_id = b.toUpperCase();
            if (b && !/^PG[1-9]\d{0,7}$/.test(pg_id)) return announce("Укажите номер издания в виде PG345.");
            const suffix = a ? " у автора " + a : b ? " в издании " + pg_id : " в корпусе";
            return run("Покажи примеры выбранных слов" + suffix + ".", a ? {author:a} : b ? {pg_id} : {});
          }
          if (!a) return announce("Укажите автора.");
          if (a.toLowerCase() === b.toLowerCase()) return announce("Для сравнения нужны разные авторы.");
          run("Сравни частоты выбранных слов в книгах " + a + (b ? " и " + b : "") + ".",
              b ? {author:a, author2:b} : {author:a});
        });
        const first = field(f, examples ? "Автор" : "Автор для сравнения", "Оскар Уайльд");
        const second = field(f, examples ? "Или издание" : "Второй автор, если нужен", examples ? "PG345" : "Чарльз Диккенс");
        first.autofocus = true;
        first.required = !examples;
        first.maxLength = 96;
        second.maxLength = examples ? 10 : 96;
        if (examples && item.scope?.book_id) second.value = item.scope.book_id;
        else first.value = formAuthor(item.scope);
        submitButton(f, examples ? "Показать" : "Сравнить");
        if (examples) body.append(node("p", null, "Оставьте оба поля пустыми для поиска по всему корпусу."));
      });
    }

    function wordPanel(item, body) {
      const words = item.words;
      const subset = state.selected;
      const n = chosen().length;
      const line = node("div", "wr-row wr-selection");
      const summary = node("strong", "wr-grow", subset.length ? n + " из " + words.length : count(n));
      if (subset.length) summary.prepend(node("span", "wr-selected", "Выбрано "));
      line.append(summary);
      const select = (values, focus) => {
        if (!locked) {
          anchor = focus ?? -1;
          model.select(values);
          // Presets and reset can hide their own button. Leave keyboard
          // focus on a visible word rather than on the detached control.
          const group = panel.querySelector(".wr-chips");
          if (group && focus == null) group.scrollTop = 0;
          panel.querySelectorAll(".wr-chip")[focus ?? 0]?.focus({preventScroll:true});
          announce();
        }
      };
      const all = button("Выбрать все", () => select(words), "wr-subtle");
      all.setAttribute("aria-label", "Выбрать все");
      all.append(node("span", "wr-short", "Все"));
      all.hidden = !subset.length || subset.length === words.length;
      line.append(all);
      for (const size of [50, 30]) {
        if (words.length <= size) continue;
        const preset = button("Первые " + size, () => select(words.slice(0, size)), "wr-subtle");
        preset.hidden = !!subset.length;
        line.append(preset);
      }
      const reset = button("Сбросить", () => select([]), "wr-subtle");
      reset.hidden = !subset.length;
      const add = button("В подборку", () => collections([...chosen()]), "wr-save", "plus");
      line.append(reset, add);
      const chips = node("div", "wr-chips");
      chips.setAttribute("role", "group");
      chips.setAttribute("aria-label", "Выбор слов");
      words.forEach((word, i) => {
        const chip = button(word, event => {
          const selected = new Set(subset);
          if (event.shiftKey && anchor >= 0) {
            for (let j = Math.min(i, anchor); j <= Math.max(i, anchor); j++) selected.add(words[j]);
          } else if (selected.has(word)) selected.delete(word);
          else selected.add(word);
          select(words.filter(w => selected.has(w)), i);
        }, "wr-chip");
        chip.dataset.word = word;
        chip.setAttribute("aria-pressed", String(subset.includes(word)));
        chip.onkeydown = event => {
          const to = {Home:0, End:words.length-1, ArrowLeft:i-1, ArrowRight:i+1}[event.key];
          if (Number.isInteger(to)) {
            event.preventDefault();
            chips.children[to]?.focus();
          }
        };
        chips.append(chip);
      });
      const actions = node("div", "wr-row wr-actions");
      const glyph = {usage:"chart", period:"trend", examples:"quote", compare:"compare"};
      const short = {usage:"Частота", common:"Частые"};
      const action = key => {
        const b = button(labels[key], () => request(key), key === "usage" ? "wr-primary" : "", glyph[key]);
        b.dataset.action = key;
        if (short[key]) {
          b.setAttribute("aria-label", labels[key]);
          b.append(node("span", "wr-short", short[key]));
        }
        b.disabled = n > limit(key);
        if (b.disabled) b.title = "Выберите не более " + limit(key) + " слов.";
        return b;
      };
      const other = node("div", "wr-row wr-other");
      other.append(action("examples"), action("compare"), action("level"));
      const help = node("small", "wr-caption",
        "Частота по wordfreq до 2021 года включительно. Частые слова встречаются от 10 раз на миллион.");
      const toggle = button("Ещё", () => {
        more = !more;
        showMore();
        if (more && body.scrollHeight > body.clientHeight) body.scrollTop = body.scrollHeight;
      }, "wr-subtle wr-more", "down");
      const showMore = () => {
        toggle.setAttribute("aria-expanded", String(more));
        toggle.querySelector("span").textContent = more ? "Скрыть" : "Ещё";
        other.hidden = help.hidden = !more;
      };
      showMore();
      actions.append(action("usage"), action("common"), action("period"), action("translate"), toggle);
      body.append(line, chips, actions, other);
      if (n > 30) body.append(node("small", "wr-caption", n > 50
        ? "Выберите до 50 слов, для перевода и уровня — до 30."
        : "Для перевода и уровня выберите до 30 слов."));
      body.append(help);
    }

    function draw() {
      const item = active();
      const bodyScroll = panel.querySelector(".wr-body")?.scrollTop || 0;
      const scroll = panel.querySelector(".wr-chips")?.scrollTop || 0;
      const top = node("div", "wr-top");
      const toggle = () => {
        expanded = !expanded;
        folded = !expanded;
        draw();
        panel.querySelector(".wr-toggle")?.focus({preventScroll:true});
      };
      const title = button("Исследование", toggle, "wr-toggle", "notebook");
      title.setAttribute("aria-expanded", String(expanded));
      if (!expanded && item) title.append(node("small", null, "№ " + itemNo(item.id)));
      const shelf = button("Результаты", history, "wr-subtle", "history");
      if (state.items.length) shelf.append(node("small", null, state.items.length));
      shelf.disabled = !state.items.length || locked;
      const saved = button("Подборки", () => collections(), "wr-subtle", "folder");
      if (state.collections.length) saved.append(node("small", null, state.collections.length));
      saved.disabled = locked;
      title.append(icon(expanded ? "up" : "down"));
      title.title = expanded ? "Свернуть исследование" : "Развернуть исследование";
      shelf.title = "Результаты";
      saved.title = "Подборки";
      const local = node("span", "wr-local");
      local.append(icon(state.remote ? "account" : "device"), node("span", null, storage()));
      local.title = storageHelp();
      top.append(title, local, shelf, saved);
      if (typeof model.reader === "function") {
        const entry = button("Профиль", () => reader(), "wr-reader-open", "reader");
        entry.dataset.testid = "reader-open";
        entry.title = "Профиль читателя";
        entry.setAttribute("aria-haspopup", "dialog");
        entry.disabled = locked;
        top.append(entry);
      }
      panel.replaceChildren(top);
      if (!expanded) return;
      const body = node("fieldset", "wr-body");
      body.disabled = locked;
      if (item) {
        const line = node("div", "wr-row wr-source");
        const parent = state.items.find(p => p.id === item.parent_id);
        if (parent) {
          const from = button("Из № " + itemNo(parent.id), () => activate(parent), "wr-subtle", "branch");
          from.title = "Вернуться к исходному результату · " + source(parent);
          line.append(from);
        }
        const heading = node("strong", "wr-grow", "№ " + itemNo(item.id) + " · " + source(item));
        heading.title = source(item);
        line.append(heading);
        if (hasPreview(item)) line.append(button("Ответ", () => preview(item), "wr-subtle", "read"));
        line.append(button("Снять контекст", () => change(() => model.activate(null), "Контекст снят."), "wr-subtle", "close"));
        for (const b of line.querySelectorAll("button:not([title])")) b.title = b.textContent;
        body.append(line);
        const tags = description(item);
        if (tags.length) {
          const scope = node("div", "wr-scope");
          for (const tag of tags) scope.append(node("span", null, tag));
          body.append(scope);
        }
        if (item.words.length) wordPanel(item, body);
        else if (item.action === "reader" && typeof model.reader === "function") {
          const row = node("div", "wr-row");
          row.append(button("Отметить прочитанные книги", reader, "wr-save", "read"));
          body.append(row);
        }
      } else {
        body.append(node("p", null, state.items.length
          ? "Контекст снят. Выберите прошлый результат или откройте подборку."
          : "Запросите список слов в чате, например «Какие слова характерны для Оскара Уайльда?»"));
      }
      panel.append(body);
      body.scrollTop = bodyScroll;
      const group = body.querySelector(".wr-chips");
      if (group) group.scrollTop = scroll;
    }

    const unsubscribe = model.subscribe(next => {
      const before = state.activeId;
      const focused = document.activeElement;
      const index = panel.contains(focused) ? [...panel.querySelectorAll("button")].indexOf(focused) : -1;
      state = next || model.get();
      if (state.activeId !== before) {
        anchor = -1;
        more = false;
        if (!folded && state.activeId) expanded = true;
        for (const old of panel.querySelectorAll(".wr-chips, .wr-body")) old.scrollTop = 0;
      }
      draw();
      refreshReader?.();
      if (index >= 0 && before === state.activeId)
        panel.querySelectorAll("button")[index]?.focus({preventScroll:true});
      announce();
    });
    draw();
    announce();
    return {
      busy(value) {
        if (!!value === locked) return;
        locked = !!value;
        if (locked) close();
        draw();
        if (locked && message) announce();
      },
      destroy() {
        unsubscribe();
        close();
        root.remove();
      },
    };
  }

  window.WCResearch = Object.freeze({mount});
})();
