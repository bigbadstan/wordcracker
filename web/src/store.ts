import { create } from "zustand";
import { streamSse } from "./sse";
import type { DoneEnvelope, StopReason, Table, ToolTraceItem, TraceEntry } from "./types";

type Status = "idle" | "streaming" | "done" | "error";
type Turn = { role: "user" | "assistant"; content: string };
type Retry = { research?: ReturnType<typeof WCAccount.model.context> & Partial<Operation> };

// In-memory, per tab. Match clean_history's UTF-8 JSON budget, including
// spaces after separators, and discard whole pairs from the oldest end.
function appendPair(history: Turn[], question: string, answer: string): Turn[] {
  const turns: Turn[] = [...history, { role: "user", content: question },
                         { role: "assistant", content: answer }];
  const encoder = new TextEncoder();
  while (turns.length > 50 || encoder.encode(JSON.stringify(turns)).length + 4 * turns.length > 65536) {
    turns.splice(0, 2);
  }
  return turns;
}

function isTable(value: unknown): value is Table {
  const table = value as Table;
  return typeof table?.tool === "string" && Array.isArray(table.columns)
    && table.columns.every(c => typeof c === "string")
    && Array.isArray(table.rows) && table.rows.every(Array.isArray);
}

// An empty answer_md in data-only mode still represents a visible answer.
// Keep the actual table contents for follow-ups. The word-list parser
// reads the first column, so prefer the column marked as a word.
function tableHistory(tables: Table[]): string {
  const cell = (value: unknown) => String(value ?? "").replaceAll("|", "\\|").replace(/[\r\n]+/g, " ");
  return tables.map(table => {
    const word = table.columns.findIndex(c => table.col_meta?.[c]?.kind === "word");
    const order = table.columns.map((_, i) => i);
    if (word > 0) order.unshift(...order.splice(word, 1));
    const row = (values: unknown[]) => "| " + order.map(i => cell(values[i])).join(" | ") + " |";
    const header = table.columns.map((c, i) => i === word ? "Слово" : c);
    return [row(header), row(order.map(() => "---")), ...table.rows.map(row)].join("\n");
  }).join("\n\n");
}

interface ChatState {
  question: string;
  dataOnly: boolean;
  status: Status;
  history: Turn[];
  clearHistory: () => void;
  answer: string;
  tables: Table[];
  trace: TraceEntry[];
  toolTrace: ToolTraceItem[];
  error: string | null;
  stopReason: StopReason | null;
  partial: boolean;
  retry: Retry | null;
  setQuestion: (q: string) => void;
  setDataOnly: (v: boolean) => void;
  send: (q?: string, operation?: Operation) => Promise<void>;
  abort: () => void;
  exportXlsx: () => Promise<void>;
}

// A reader operation includes private marks. Never queue that snapshot for a
// later retry after a cancellation, a network failure or a profile reset.
function failed(retry: Retry | null, message: string | null) {
  if (retry?.research?.action !== "reader") return {retry, error:message};
  return {retry:null, question:"", error:
    (message ? message + " " : "") + "Откройте профиль и запросите подборку заново с текущими настройками."};
}

let controller: AbortController | null = null;

export const useChat = create<ChatState>((set, get) => ({
  question: "",
  dataOnly: false,
  status: "idle",
  history: [],
  clearHistory: () => {
    get().abort();
    globalThis.WCAccount?.model?.clear();
    set({ history: [], question: "", status: "idle", answer: "", tables: [], trace: [],
          toolTrace: [], error: null, stopReason: null, partial: false, retry: null });
  },
  answer: "",
  tables: [],
  trace: [],
  toolTrace: [],
  error: null,
  stopReason: null,
  partial: false,
  retry: null,

  setQuestion: (q) => set(s => s.status !== "streaming" && s.retry && s.question !== q
    ? {question:q, retry:null, status:"idle", error:null}
    : {question:q}),
  setDataOnly: (v) => set({ dataOnly: v }),

  abort: () => {
    if (get().status !== "streaming") return;
    controller?.abort();
    controller = null;
    set({ status: "idle", answer: "", tables: [], trace: [], toolTrace: [],
          ...failed(get().retry, null) });
  },

  send: async (q, operation) => {
    const question = (q ?? get().question).trim();
    if (!question || get().status === "streaming") return;
    if ([...question].length > 4000) {
      set({ error: "Сократите вопрос до 4000 символов." });
      return;
    }
    // The composer only displays a short caption for research actions.
    // Its unchanged submit must replay the original typed operation, even
    // after Stop or activating another result. Editing starts a new query.
    const notebook = globalThis.WCAccount?.model;
    const prior = q === undefined && !operation ? get().retry : null;
    const source = prior?.research?.source;
    if (source && !notebook?.get().items.some(item => item.id === source.id)) {
      set({ retry:null, question:"", status:"idle",
            error:"Исходный результат удалён. Выберите слова заново." });
      return;
    }
    const retry: Retry = prior ?? {
      research: notebook ? {...notebook.context(question, operation), ...structuredClone(operation)} : undefined
    };
    const {research} = retry;
    controller?.abort();
    const request = new AbortController();
    controller = request;
    const { history, dataOnly } = get();
    const wireHistory = globalThis.WCAccount?.requestHistory?.(question, history, research) ?? history;
    const timer = setTimeout(() => request.abort(), 180_000);
    let sawError = false;
    let overBudget = false;
    let missed = false;
    set({
      question,
      retry,
      status: "streaming",
      answer: "",
      tables: [],
      trace: [],
      toolTrace: [],
      error: null,
      stopReason: null,
      partial: false,
    });
    try {
      await streamSse(
        "/api/query",
        { question, data_only: dataOnly, history: wireHistory, research },
        ({ event, data }) => {
          if (controller !== request) return;
          switch (event) {
            case "token":
              if (typeof data.delta !== "string") throw new Error("Invalid delta");
              set((s) => ({ answer: s.answer + ((data.delta as string) ?? "") }));
              break;
            case "tool_call":
              set((s) => ({
                toolTrace: [
                  ...s.toolTrace,
                  { name: String(data.name), args: (data.args as Record<string, unknown>) ?? {}, elapsed: null, ok: null,
                    step_idx: typeof data.step_idx === "number" ? data.step_idx : undefined,
                    total: typeof data.total === "number" ? data.total : undefined },
                ],
              }));
              break;
            case "tool_result":
              missed ||= data.ok !== true;
              sawError ||= data.ok !== true && data.optional === false;
              set((s) => {
                const tt = [...s.toolTrace];
                for (let i = tt.length - 1; i >= 0; i--) {
                  if (tt[i].name === data.name && tt[i].elapsed === null) {
                    tt[i] = { ...tt[i], elapsed: Number(data.elapsed ?? 0), ok: data.ok === true };
                    break;
                  }
                }
                return { toolTrace: tt };
              });
              break;
            case "table":
              if (!isTable(data)) throw new Error("Invalid table");
              set((s) => ({ tables: [...s.tables, data] }));
              break;
            case "trace":
              overBudget ||= data.kind === "budget_exceeded";
              set((s) => ({ trace: [...s.trace, data as unknown as TraceEntry] }));
              break;
            case "error":
              sawError = true;
              set({ answer: "", error: "Не удалось завершить запрос." });
              break;
            case "done": {
              // Envelope is the source of truth: streamed tables/answer are
              // REPLACED, not merged (docs/webapp.md).
              const env = data as unknown as DoneEnvelope;
              if (!["complete", "tool_error", "max_iterations"].includes(env.stop_reason)
                  || typeof env.answer_md !== "string" || env.data_only !== dataOnly
                  || !Array.isArray(env.tables) || !env.tables.every(isTable)
                  || !Array.isArray(env.tool_trace) || env.tool_trace.some(t => typeof t?.name !== "string" || !t.args)
                  || (env.stop_reason === "complete" && (sawError || overBudget ||
                      env.tool_trace.some(t => t.ok === null) || (!dataOnly && !env.answer_md.trim())))) {
                throw new Error("Invalid final answer");
              }
              const complete = env.stop_reason === "complete";
              const context = env.answer_md.trim() ? env.answer_md : dataOnly ? tableHistory(env.tables) : "";
              if (complete && !env.partial && !missed && !env.tool_trace.some(t => !t.ok) && env.research) {
                notebook?.commit(env.research, question, context, env.tables);
              }
              set({
                status: complete ? "done" : "error",
                partial: !complete || env.partial === true || missed || env.tool_trace.some(t => t.ok === false),
                ...(complete ? {retry:null, error:null} : failed(retry, env.stop_reason === "max_iterations"
                  ? "Ответ неполный. Достигнут лимит времени или шагов."
                  : "Ответ неполный. Не удалось завершить запрос.")),
                answer: env.answer_md,
                tables: env.tables,
                toolTrace: env.tool_trace,
                stopReason: env.stop_reason,
                history: complete && context ? appendPair(history, question, context) : history,
              });
              break;
            }
            default:
              break; // forward-compat: ignore unknown events
          }
        },
        request.signal,
      );
    } catch {
      if (controller === request) {
        set({ status: "error", answer: "", tables: [], trace: [], toolTrace: [],
              ...failed(retry, request.signal.aborted ? "Истекло время ожидания." : "Ответ прерван.") });
      }
    } finally {
      clearTimeout(timer);
      if (controller === request) controller = null;
    }
  },

  exportXlsx: async () => {
    const { tables } = get();
    const signal = globalThis.WCAccount?.signal;
    if (!tables.length || signal?.aborted) return;
    try {
      const resp = await fetch("/api/export/xlsx", {
        method: "POST",
        headers: { "Content-Type": "application/json", ...globalThis.WCAccount?.authHeaders() },
        body: JSON.stringify({ tables, filename: "wordcracker_export.xlsx" }),
        signal,
      });
      globalThis.WCAccount?.check(resp);
      if (!resp.ok) throw new Error("Export failed");
      const blob = await resp.blob();
      if (signal?.aborted || get().tables !== tables) return;
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "wordcracker_export.xlsx";
      a.click();
      URL.revokeObjectURL(url);
    } catch {
      if (!signal?.aborted && get().tables === tables) set({error:"Не удалось выгрузить таблицу в Excel."});
    }
  },
}));
