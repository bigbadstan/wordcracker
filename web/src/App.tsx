import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { useChat } from "./store";
import { ResultTable } from "./components/ResultTable";
import { ToolTrace } from "./components/ToolTrace";
import { Research } from "./Research";
import { useEffect, useState } from "react";

function Progress() {
  const [seconds, setSeconds] = useState(0);
  useEffect(() => {
    const start = Date.now();
    const timer = setInterval(() => setSeconds(Math.floor((Date.now() - start) / 1000)), 1000);
    return () => clearInterval(timer);
  }, []);
  const { trace, toolTrace } = useChat();
  const plan = trace.find(t => t.kind === "plan" || t.kind === "v4_plan");
  const steps = Array.isArray(plan?.steps) ? plan.steps : [];
  const tools = [...new Set(steps.map(s => s?.tool).filter(t => typeof t === "string"))];
  const last = toolTrace.at(-1);
  const skipped = trace.filter(t => t.kind === "tool_skip").length;
  const count = last?.step_idx == null ? toolTrace.length + skipped : last.step_idx + 1;
  const total = last?.total || Number(plan?.total) || steps.length;
  const subject = last?.args.word ?? last?.args.lemma ?? last?.args.pg_id;
  let phase = plan ? "Начинаю поиск" : "Составляю план";
  if (trace.some(t => t.kind === "budget_exceeded")) phase = "Достигнут лимит, собираю доступные данные";
  else if (last?.ok === null) phase = "Шаг " + count + (total ? " из " + total : "") +
    " · " + last.name + (subject ? " · " + String(subject).slice(0, 80) : "");
  else if (last) phase = "Обрабатываю данные · выполнено " + toolTrace.filter(t => t.ok === true).length;
  return <div className="live-status">
    <div role="status">{phase}</div>
    <span>{seconds} с</span>
    {plan && <div className="plan">План · шагов {total} · {tools.join(" → ")}</div>}
  </div>;
}

export function App() {
  const s = useChat();
  const critic = s.status === "done" && !s.partial && s.trace.find(t => t.kind === "critic");
  const retry = s.status === "streaming" ? undefined : s.retry?.research;
  const words = retry?.selected.length ? retry.selected : retry?.source?.words;

  return (
    <div className="app">
      <h1>wordcracker</h1>

      <form
        className="query-form"
        onSubmit={(e) => {
          e.preventDefault();
          void s.send();
        }}
      >
        <input
          value={s.question}
          onChange={(e) => s.setQuestion(e.target.value)}
          placeholder="Спроси про корпус: «топ-10 биграмм Достоевского»…"
          disabled={s.status === "streaming"}
        />
        <button type="submit" disabled={s.status === "streaming" || !s.question.trim()}>
          {s.status === "streaming" ? "…" : s.retry ? "Повторить" : "Спросить"}
        </button>
        {s.status === "streaming" && (
          <button type="button" onClick={s.abort}>
            Стоп
          </button>
        )}
        {s.history.length > 0 && <button type="button" onClick={() => {
          if (confirm("Очистить диалог и результаты? Именованные подборки сохранятся.")) s.clearHistory();
        }}>Новый диалог</button>}
        <label className="data-only">
          <input type="checkbox" checked={s.dataOnly} disabled={s.status === "streaming"}
            onChange={(e) => s.setDataOnly(e.target.checked)} />
          только данные
        </label>
      </form>
      {retry && retry.source && <div className="notice" role="status">
        Повтор сохранит исходный выбор{words?.length ? " · " + words.slice(0, 5).join(", ") +
          (words.length > 5 ? " и ещё " + (words.length - 5) : "") : ""}.
        Чтобы задать новый вопрос, измените текст.
      </div>}

      <Research />
      {s.status === "streaming" && <Progress />}
      {s.error && <div className="error-banner" role="alert">⚠ {s.error}</div>}

      {s.status === "done" && s.partial && (
        <div className="notice" role="status">Ответ частичный. Часть дополнительных данных недоступна.</div>
      )}
      {s.status === "done" && !s.answer && !s.tables.length && (
        <div className="notice">Для этого запроса нет табличных данных.</div>
      )}
      {critic && <div className="notice">
        {critic.issues_flagged ? "Есть замечания к ответу"
          : critic.status === "checked" ? (critic.verified === true ? "Проверено" : "Ответ не подтверждён")
          : critic.status === "unavailable" ? "Проверка недоступна"
          : critic.status === "inconclusive" ? "Проверка не дала однозначного результата"
          : critic.source === "estimate" ? "Оценка модели"
          : critic.source === "evidence" && ["word_usage_reference", "research_common"].includes(String(s.trace.find(t => t.kind === "intent")?.label)) ? "Оценка wordfreq"
          : critic.source === "evidence" ? "Таблица из данных корпуса"
          : "Без дополнительной проверки"}
      </div>}

      {s.answer && (
        <div className="answer">
          {/* react-markdown v10: components prop; tables come from
              structured data below, NOT from markdown */}
          <ReactMarkdown skipHtml disallowedElements={["img"]} remarkPlugins={[remarkGfm]}>
            {s.answer}
          </ReactMarkdown>
        </div>
      )}

      {s.tables.length > 0 && (
        <div className="tables">
          {s.tables.map((t, i) => (
            <ResultTable key={`${t.tool}-${i}`} table={t} />
          ))}
          <button className="export-btn" disabled={s.status === "streaming"} onClick={() => void s.exportXlsx()}>
            в Excel
          </button>
        </div>
      )}

      <ToolTrace />
    </div>
  );
}
