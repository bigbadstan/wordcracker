/* One bootstrap for the React and standalone shells. No Google library,
 * user data or account API requests are needed after local-mode bootstrap. */
(() => {
  "use strict";
  let csrf = "", model = null, expired = false;
  const session = new AbortController();
  const authHeaders = () => csrf ? {"X-WC-CSRF": csrf} : {};
  const channel = "BroadcastChannel" in window ? new BroadcastChannel("wc-account-v1") : null;
  const element = (tag, text) => {
    const node = document.createElement(tag);
    node.textContent = text;
    return node;
  };

  async function post(path, body = {}) {
    const timeout = AbortSignal.timeout(15000);
    const response = await fetch("/api/account/" + path, {
      method:"POST", credentials:"same-origin", cache:"no-store", redirect:"error",
      headers:{"Content-Type":"application/json", "X-WC-Client":"1", ...authHeaders()},
      body: JSON.stringify(body), signal: AbortSignal.any?.([session.signal, timeout]) ?? timeout
    });
    if (!response.ok) throw Object.assign(new Error("Account unavailable"), {status:response.status});
    return response.json();
  }

  function lock(message) {
    if (expired) return;
    expired = true;
    session.abort();
    model?.destroy();
    csrf = "";
    const panel = element("main", "");
    panel.className = "wc-login";
    panel.append(element("h1", "Wordcracker"), element("p", message));
    const reload = element("button", "Открыть заново");
    reload.onclick = () => location.reload();
    panel.append(reload);
    document.body.classList.remove("wc-pending");
    document.body.replaceChildren(panel);
  }

  const ended = () => lock("Сеанс завершён. Войдите снова.");
  function check(response) {
    if (csrf && [401,403].includes(response.status)) ended();
    return response;
  }

  function showLogin(info) {
    if (channel) channel.onmessage = event => {
      if (event.data !== "changed" || expired) return;
      lock("Аккаунт изменился. Обновляем страницу…");
      location.reload();
    };
    const box = document.getElementById("wc-gate");
    box.className = "wc-login";
    const target = element("div", "");
    const status = element("p", "Загружаю вход через Google…");
    status.setAttribute("role", "status");
    box.replaceChildren(element("small", "WORDCRACKER"), element("h1", "Ваши исследования"),
      element("p", "Войдите через Google, чтобы открыть подборки и продолжить работу на любом устройстве."),
      target, status, element("small", "При первом входе Wordcracker создаст аккаунт. Результаты и подборки сохраняются на сервере Wordcracker."));
    const sdk = document.createElement("script");
    sdk.async = true;
    sdk.src = "https://accounts.google.com/gsi/client";
    sdk.onerror = () => lock("Не удалось загрузить вход через Google. Проверьте соединение.");
    sdk.onload = () => {
      if (expired) return;
      try {
        window.google.accounts.id.initialize({
          client_id: info.clientId, nonce: info.nonce, auto_select:false,
          callback: async ({credential}) => {
            if (expired || target.hidden) return;
            target.hidden = true;
            status.textContent = "Открываю блокнот…";
            try {
              await post("google", {credential, nonce: info.nonce});
              if (expired) return;
              channel?.postMessage("changed");
              location.reload();
            } catch { lock("Не удалось подтвердить вход. Попробуйте ещё раз."); }
          }
        });
        window.google.accounts.id.renderButton(target, {theme:"outline", size:"large", locale:"ru", text:"signin_with"});
        status.textContent = "";
      } catch { sdk.onerror(); }
    };
    document.head.append(sdk);
  }

  function showAccount(info) {
    csrf = info.csrf;
    model = window.WCNotebook.remote({
      state: info.state, revision: info.revision,
      save: (state, revision) => post("notebook", {state, revision}),
      onExpired: ended
    });
    const box = document.getElementById("wc-account");
    const status = element("span", "");
    status.setAttribute("role", "status");
    const retry = element("button", "Сохранить");
    retry.onclick = () => model.flush();
    const logout = element("button", "Выйти");
    const update = state => {
      status.textContent = state.saving ? "Сохраняю…" : state.dirty ? "Не сохранено" : "Сохранено";
      retry.hidden = !state.dirty || state.saving || state.blocked;
    };
    update(model.get());
    model.subscribe(update);
    logout.onclick = async () => {
      logout.disabled = true;
      try {
        const saved = await model.flush();
        if (expired || (!saved && !confirm("Есть несохранённые изменения. Выйти и потерять их?"))) return;
        await post("logout");
        channel?.postMessage("changed");
        ended();
        location.reload();
      } catch (err) {
        if ([401,403].includes(err.status)) ended();
        else status.textContent = "Выход не выполнен. Повторите.";
      } finally { logout.disabled = false; }
    };
    box.append(element("strong", info.name), status, retry, logout);
    const left = info.expires * 1000 - Date.now();
    setTimeout(ended, Math.max(0, left));
    addEventListener("pageshow", event => {
      if (event.persisted || Date.now() >= info.expires * 1000) ended();
    });
    if (channel) channel.onmessage = ended;
  }

  async function start(key, ready) {
    try {
      const info = await post("bootstrap");
      if (info.mode === "login") return showLogin(info);
      if (info.mode === "local") model = window.WCNotebook.create({key});
      else if (info.mode === "account" && info.csrf) showAccount(info);
      else throw new Error("Unexpected account response");
      await ready(model, info.mode === "account");
      document.getElementById("wc-gate")?.remove();
      document.body.classList.remove("wc-pending");
    } catch { lock("Не удалось открыть блокнот. Проверьте соединение и повторите попытку."); }
  }

  function history() {
    const saved = model?.get().items || [];
    // Match clean_history's UTF-8 JSON budget, including spaces after
    // separators. Keep a contiguous suffix of complete question/answer pairs.
    const encoder = new TextEncoder(), turns = [];
    let size = 2; // outer []
    for (let i = saved.length - 1; i >= 0 && turns.length < 50; i--) {
      const r = saved[i];
      if (!r.answer_md || !r.question) continue;
      const pair = [{role:"user", content:r.question}, {role:"assistant", content:r.answer_md}];
      size += encoder.encode(JSON.stringify(pair)).length - 2 + (turns.length ? 1 : 0) + 4 * pair.length;
      if (size > 65536) break;
      turns.unshift(...pair);
    }
    return turns;
  }
  // A v1 source is self-contained. Only the repeat shortcut and the
  // immediate author clarification use a prior pair (rag_v2._dialogue_context).
  // Never go looking for a match in an older turn or another saved branch.
  function requestHistory(question, turns, research) {
    if (research?.version !== 1) return turns;
    if (research.action) return [];
    const q = question.trim();
    const repeat = /^(?:повтори(?:те)?|repeat|снова|перепиши|перескажи|say\s+(?:it\s+)?again|повтор)\s*[?.!]?$/iu.test(q);
    const name = /^[A-Za-zЀ-ӿ'][A-Za-zЀ-ӿ'-]{1,49}\s*,\s+[A-Za-zЀ-ӿ'][A-Za-zЀ-ӿ'. -]{1,99}\s*[.!?]?$/u;
    if (!repeat && !name.test(q)) return [];
    if (repeat && research.source?.id) {
      const saved = model?.get().items ?? [];
      const item = saved.find(r => r.id === research.source.id);
      if (!item && saved.some(r => r.id)) return [];
      if (item) {
        if (!item.question?.trim() || !item.answer_md?.trim()) return [];
        const pair = [{role:"user",content:item.question},{role:"assistant",content:item.answer_md}];
        return new TextEncoder().encode(JSON.stringify(pair)).length + 8 <= 65536 ? pair : [];
      }
    }
    if (turns.length < 2) return [];
    const [user, reply] = turns.slice(-2);
    if (user?.role !== "user" || reply?.role !== "assistant" ||
        !user.content?.trim() || !reply.content?.trim()) return [];
    const clarify = /под\s+фамилией|в\s+корпусе\s+несколько\s+авторов|кого\s+ты\s+имеешь\s+в\s+виду/iu;
    if (!repeat && (!clarify.test(reply.content) ||
        !reply.content.toLowerCase().includes(q.replace(/[ .!?]+$/, "").toLowerCase()))) return [];
    return [user, reply];
  }
  window.WCAccount = Object.freeze({start, get model() {return model;}, history, requestHistory, authHeaders, check,
    signal: session.signal});
})();
