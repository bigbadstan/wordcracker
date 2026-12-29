import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { App } from "./App";
import { useChat } from "./store";
import "./styles.css";

void WCAccount.start("wc-web-notebook-v1", model => {
  const history = WCAccount.history();
  const {items, activeId} = model.get();
  const active = items.find(r => r.id === activeId);
  useChat.setState({history, answer:active?.answer_md ?? "", tables:active?.tables ?? []});
  createRoot(document.getElementById("root")!).render(<StrictMode><App /></StrictMode>);
});
