"use client";

import { useState } from "react";
import { ArrowUp, Download } from "lucide-react";
import { api } from "@/lib/api";
import type { ChatMessage, Dataset } from "@/types";
import DataTable from "./DataTable";
import EChartView from "./EChartView";
import ProofCard from "./ProofCard";

interface Props {
  chatId: string | null;
  dataset: Dataset | null;
  messages: ChatMessage[];
  mode: "analyst" | "executive";
  onModeChange: (mode: "analyst" | "executive") => void;
  sending: boolean;
  onSend: (text: string) => void;
}

const SUGGESTIONS = [
  "Summarize this dataset and flag data gaps",
  "Top segments by value (bar chart)",
  "Find outliers and anomalies",
];

export default function ChatWorkbench({ chatId, dataset, messages, mode, onModeChange, sending, onSend }: Props) {
  const [input, setInput] = useState("");

  function submit(text = input) {
    const trimmed = text.trim();
    if (!trimmed || sending) return;
    setInput("");
    onSend(trimmed);
  }

  return (
    <div className="flex min-h-0 flex-1 flex-col bg-white">
      {/* Message area */}
      <div className="flex-1 overflow-y-auto px-6 py-8">
        <div className="mx-auto flex max-w-3xl flex-col gap-6">
          {messages.length === 0 ? (
            <div className="flex min-h-[52vh] flex-col items-center justify-center text-center">
              <h2 className="text-3xl font-semibold tracking-tight text-black">
                {dataset ? `Analyze ${dataset.name}` : "What can I help you analyze?"}
              </h2>
              <p className="mt-2 text-sm text-neutral-500">
                {dataset
                  ? `${dataset.row_count.toLocaleString()} rows · Health ${dataset.health_score}/100`
                  : "Upload a dataset or start a conversation."}
              </p>
              <div className="mt-6 flex flex-wrap justify-center gap-2">
                {SUGGESTIONS.map((s) => (
                  <button
                    key={s}
                    type="button"
                    onClick={() => submit(s)}
                    className="rounded-full border border-neutral-200 bg-white px-4 py-2 text-xs font-medium text-neutral-700 transition hover:border-black hover:text-black"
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
                  <div className="w-full max-w-full">
                    <div className="mb-1 text-[11px] font-medium text-neutral-400">
                      EMMA · {m.mode}
                    </div>
                    <div className="rounded-2xl border border-neutral-200 bg-white p-4 text-sm leading-relaxed text-black">
                      <p className="whitespace-pre-wrap">{m.content}</p>
                      {m.chart && <EChartView spec={m.chart} />}
                      {m.table && m.table.length > 0 && <DataTable rows={m.table} />}
                      {m.proof && <ProofCard proof={m.proof} />}
                      {m.followups?.length > 0 && (
                        <div className="mt-3 flex flex-wrap gap-1.5">
                          {m.followups.map((f, i) => (
                            <button
                              key={i}
                              type="button"
                              onClick={() => submit(f)}
                              className="rounded-full border border-neutral-200 bg-neutral-50 px-3 py-1 text-[11px] text-neutral-700 transition hover:border-black hover:bg-white hover:text-black"
                            >
                              {f}
                            </button>
                          ))}
                        </div>
                      )}
                    </div>
                  </div>
                )}
              </div>
            ))
          )}

          {sending && (
            <div className="text-sm text-neutral-500">Analyzing...</div>
          )}
        </div>
      </div>

      {/* Clean bottom composer */}
      <div className="border-t border-neutral-100 bg-white px-6 py-4">
        <div className="mx-auto max-w-3xl">
          <div className="flex items-end gap-2 rounded-2xl border border-neutral-300 bg-white p-2 pl-4 transition focus-within:border-black">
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
              className="max-h-40 min-h-[38px] flex-1 resize-none border-0 bg-transparent py-2 text-sm text-black outline-none placeholder:text-neutral-400"
            />
            <button
              type="button"
              disabled={sending || !input.trim()}
              onClick={() => submit()}
              className="grid h-9 w-9 shrink-0 place-items-center rounded-xl bg-black text-white transition hover:bg-neutral-800 disabled:bg-neutral-200 disabled:text-neutral-400"
              aria-label="Send message"
            >
              <ArrowUp className="h-4 w-4" />
            </button>
          </div>
          <div className="mt-2 flex items-center justify-between px-1 text-[11px] text-neutral-400">
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => onModeChange(mode === "analyst" ? "executive" : "analyst")}
                className="font-medium text-neutral-600 hover:text-black"
              >
                Mode: {mode === "analyst" ? "Analyst" : "Executive"}
              </button>
              {chatId && messages.length > 0 && (
                <>
                  <span>·</span>
                  <a
                    href={api.exportChatUrl(chatId)}
                    className="inline-flex items-center gap-1 font-medium text-neutral-600 hover:text-black"
                  >
                    <Download className="h-3 w-3" /> Export Memo
                  </a>
                </>
              )}
            </div>
            <span>DuckDB read-only SQL</span>
          </div>
        </div>
      </div>
    </div>
  );
}
