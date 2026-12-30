import { useEffect, useRef } from "react";
import { createRoot } from "react-dom/client";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import type { DoneEnvelope, Table } from "./types";
import { useChat } from "./store";

interface Notebook {
  get(): {activeId:string|null; items:Array<{id:string;answer_md:string;tables?:Table[]}>};
  subscribe(listener: (state: ReturnType<Notebook["get"]>)=>void):()=>void;
  context(question?:string, operation?:Operation): Partial<Operation> & {version:number;source:{id:string;words:string[];scope:object}|null;selected?:string[]};
  commit(research: DoneEnvelope["research"], question:string, answer:string, tables:Table[]): boolean;
  clear(): void;
}

interface Panel {
  busy(value:boolean):void;
  destroy():void;
}

declare global {
  type Operation = {action:string; params:Record<string,unknown>};
  var WCAccount: {
    model:Notebook;
    signal:AbortSignal;
    start(key:string, ready:(model:Notebook)=>void):Promise<void>;
    authHeaders():Record<string,string>;
    check(response:Response):Response;
    history():Array<{role:"user"|"assistant";content:string}>;
    requestHistory?(question:string, turns:ReturnType<typeof WCAccount.history>,
                   research?:ReturnType<Notebook["context"]> & Partial<Operation>):ReturnType<typeof WCAccount.history>;
  };
  var WCResearch: {
    mount(target:HTMLElement, opts:{
      model:Notebook;
      send:(q:string,action:string,params:Record<string,unknown>)=>void;
      render:(el:HTMLElement,md:string)=>()=>void;
      theme:"dark"|"light";
    }): Panel;
  };
}

export function Research() {
  const element = useRef<HTMLDivElement>(null);
  const panel = useRef<Panel | null>(null);
  const busy = useChat(s => s.status === "streaming");
  useEffect(() => {
    const ui = WCResearch.mount(element.current!, {
      model: WCAccount.model,
      theme: matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light",
      send: (q,action,params) => void useChat.getState().send(q,{action,params}),
      render(el,md) {
        const root = createRoot(el);
        root.render(<ReactMarkdown skipHtml disallowedElements={["img"]} remarkPlugins={[remarkGfm]}>{md}</ReactMarkdown>);
        return () => root.unmount();
      },
    });
    panel.current = ui;
    return () => { panel.current = null; ui.destroy(); };
  }, []);
  useEffect(() => panel.current?.busy(busy), [busy]);
  return <div ref={element} />;
}
