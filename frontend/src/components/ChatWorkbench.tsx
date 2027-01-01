"use client";

import { useState } from "react";
import { ArrowUp } from "lucide-react";
import type { ChatMessage, Dataset } from "@/types";
import DataTable from "./DataTable";
import EChartView from "./EChartView";
import ProofCard from "./ProofCard";

interface Props {
  dataset: Dataset | null;
  messages: ChatMessage[];
  sending: boolean;
  onSend: (text: string) => void;
}

const SUGGESTIONS = [
  "Summarize this dataset and flag data gaps",
  "Top segments by value (bar chart)",
  "Find outliers and anomalies",
];

export default function ChatWorkbench({ dataset, messages, sending, onSend }: Props) {
  const [input, setInput] = useState("");

  function submit(text = input) {
    const trimmed = text.trim();
    if (!trimmed || sending) return;
    setInput("");
    onSend(trimmed);
  }

  return (
    <div className="flex min-h-0 flex-1 flex-col bg-white">
      <div className="flex-1 overflow-y-auto px-6 py-8">
        <div className="mx-auto flex max-w-3xl flex-col gap-6">
          {messages.length === 0 ? (
            <div className="flex min-h-[58vh] flex-col items-center justify-center text-center">
              <h2 className="text-3xl font-semibold tracking-tight text-black">
                {dataset ? dataset.name : "What can I help you analyze?"}
              </h2>
              <p className="mt-2 text-sm text-neutral-500">
                {dataset
                  ? `${dataset.row_count.toLocaleString()} rows · Health ${dataset.health_score}/100`
                  : "Upload a dataset or start chatting."}
              </p>
              <div className="mt-6 flex flex-wrap justify-center gap-2">
                {SUGGESTIONS.map((s) => (
                  <button
                    key={s}
                    type="button"
                    onClick={() => submit(s)}
                    className="rounded-full bg-neutral-100 px-4 py-1.5 text-xs font-medium text-neutral-700 transition hover:bg-black hover:text-white"
                  >
                    {s}
                  </button>
                ))}
              </div>
            </div>
          ) : (
            messages.map((m) => (
              <div key={m.id} className={`flex ${m.role === "user" ? "justify-end" : "justify-start"}`}>
                {m.role === "user" ? (
                  <div className="max-w-[78%] rounded-2xl bg-black px-4 py-2.5 text-sm leading-relaxed text-white">
                    <p className="whitespace-pre-wrap">{m.content}</p>
                  </div>
                ) : (
                  <div className="w-full max-w-full space-y-2">
                    <div className="text-[11px] font-medium text-neutral-400">EMMA · {m.mode}</div>
                    <p className="whitespace-pre-wrap text-sm leading-relaxed text-black">{m.content}</p>
                    {m.chart && <EChartView spec={m.chart} />}
                    {m.table && m.table.length > 0 && <DataTable rows={m.table} />}
                    {m.proof && <ProofCard proof={m.proof} />}
                    {m.followups?.length > 0 && (
                      <div className="flex flex-wrap gap-1.5 pt-1">
                        {m.followups.map((f, i) => (
                          <button
                            key={i}
                            type="button"
                            onClick={() => submit(f)}
                            className="rounded-full bg-neutral-100 px-3 py-1 text-[11px] text-neutral-700 transition hover:bg-black hover:text-white"
                          >
                            {f}
                          </button>
                        ))}
                      </div>
                    )}
                  </div>
                )}
              </div>
            ))
          )}

          {sending && <div className="text-sm text-neutral-500">Analyzing...</div>}
        </div>
      </div>

      {/* Minimal borderless-feel bottom composer */}
      <div className="bg-white px-6 pb-5 pt-2">
        <div className="mx-auto flex max-w-3xl items-end gap-2 rounded-2xl bg-neutral-100 p-2 pl-4 transition focus-within:ring-1 focus-within:ring-black">
          <textarea
            rows={1}
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                submit();
              }
            }}
            placeholder="Message EMMA..."
            className="max-h-40 min-h-[36px] flex-1 resize-none border-0 bg-transparent py-2 text-sm text-black outline-none placeholder:text-neutral-500"
          />
          <button
            type="button"
            disabled={sending || !input.trim()}
            onClick={() => submit()}
            className="grid h-9 w-9 shrink-0 place-items-center rounded-xl bg-black text-white transition hover:bg-neutral-800 disabled:bg-neutral-300 disabled:text-neutral-500"
            aria-label="Send message"
          >
            <ArrowUp className="h-4 w-4" />
          </button>
        </div>
      </div>
    </div>
  );
}
