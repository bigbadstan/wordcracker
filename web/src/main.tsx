import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { App } from "./App";
import { useChat } from "./store";
import "./styles.css";

void WCAccount.start("wc-web-notebook-v1", model => {
  const history = WCAccount.history();
  let current = model.get().activeId;
  const restore = (state:ReturnType<typeof model.get>) => {
    const active = state.items.find(r => r.id === state.activeId);
    useChat.setState({answer:active?.answer_md ?? "", tables:active?.tables ?? [],
      toolTrace:[], trace:[], error:null, status:"idle", stopReason:null, partial:false});
  };
  useChat.setState({history});
  restore(model.get());
  const unsubscribe = model.subscribe(state => {
    if (state.activeId === current) return;
    current = state.activeId;
    // A commit is followed by the authoritative stream envelope. Manual
    // switches restore their own answer and tables, never a previous trace.
    if (useChat.getState().status !== "streaming") restore(state);
  });
  const root = createRoot(document.getElementById("root")!);
  WCAccount.signal.addEventListener("abort", () => {
    unsubscribe();
    useChat.getState().abort();
    root.unmount();
    useChat.setState(useChat.getInitialState(), true);
  }, {once:true});
  root.render(<StrictMode><App /></StrictMode>);
});
