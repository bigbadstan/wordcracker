import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { useChat } from "./store";
import { ResultTable } from "./components/ResultTable";
import { ToolTrace } from "./components/ToolTrace";

export function App() {
  const s = useChat();
  const critic = s.status === "done" && s.trace.find(t => t.kind === "critic");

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
          {s.status === "streaming" ? "…" : s.status === "error" ? "Повторить" : "Спросить"}
        </button>
        {s.status === "streaming" && (
          <button type="button" onClick={s.abort}>
            Стоп
          </button>
        )}
        {s.history.length > 0 && <button type="button" onClick={s.clearHistory}>Новый диалог</button>}
        <label className="data-only">
          <input type="checkbox" checked={s.dataOnly} disabled={s.status === "streaming"}
            onChange={(e) => s.setDataOnly(e.target.checked)} />
          только данные
        </label>
      </form>

      {s.error && <div className="error-banner">⚠ {s.error}</div>}
      {s.stopReason === "max_iterations" && (
        <div className="notice">ответ обрезан по лимиту шагов</div>
      )}

      {s.status === "done" && s.toolTrace.some(t => t.ok === false) && (
        <div className="notice">Часть дополнительных данных недоступна.</div>
      )}
      {critic && <div className="notice">
        {critic.issues_flagged ? "Есть замечания к ответу"
          : critic.status === "checked" ? (critic.verified === true ? "Проверено" : "Ответ не подтверждён")
          : critic.status === "unavailable" ? "Проверка недоступна"
          : critic.status === "inconclusive" ? "Проверка не дала однозначного результата"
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
          <button className="export-btn" onClick={() => void s.exportXlsx()}>
            в Excel
          </button>
        </div>
      )}

      <ToolTrace />
    </div>
  );
}
