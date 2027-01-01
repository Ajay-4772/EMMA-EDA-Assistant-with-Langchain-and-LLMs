"use client";

import { useState } from "react";
import { Download, Send, Sparkles } from "lucide-react";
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
  "Give me an executive summary and flag any data quality gaps",
  "Show top segments by total value using a bar chart",
  "Identify outliers, anomalies, and where we might be losing revenue",
  "What are the 3 most important follow-up hypotheses to test?",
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
    <div className="flex min-h-0 flex-1 flex-col">
      <div className="flex items-center justify-between border-b border-zinc-200 bg-white px-5 py-3">
        <div>
          <h2 className="text-sm font-semibold text-zinc-950">
            {dataset ? `Analyzing: ${dataset.name}` : "Business Discussion & Strategy"}
          </h2>
          <p className="text-xs text-zinc-500">
            {dataset
              ? `${dataset.row_count.toLocaleString()} rows · Health ${dataset.health_score}/100 · Read-only DuckDB sandbox`
              : "Attach a dataset for verified SQL & charts, or discuss strategy using your Company Context."}
          </p>
        </div>

        <div className="flex items-center gap-2">
          {chatId && messages.length > 0 && (
            <a
              href={api.exportChatUrl(chatId)}
              className="inline-flex items-center gap-1.5 rounded-xl border border-zinc-200 bg-white px-3 py-1.5 text-xs font-medium text-zinc-700 hover:border-zinc-400 hover:bg-zinc-50"
              title="Download reproducible Markdown Decision Memo"
            >
              <Download className="h-3.5 w-3.5" /> Export Memo
            </a>
          )}
          <div className="inline-flex rounded-xl bg-zinc-100 p-1 text-xs">
            <button
              type="button"
              onClick={() => onModeChange("analyst")}
              className={`rounded-lg px-3 py-1.5 font-medium transition ${
                mode === "analyst" ? "bg-white text-zinc-950 shadow-sm" : "text-zinc-500 hover:text-zinc-800"
              }`}
            >
              Analyst View
            </button>
            <button
              type="button"
              onClick={() => onModeChange("executive")}
              className={`rounded-lg px-3 py-1.5 font-medium transition ${
                mode === "executive" ? "bg-white text-zinc-950 shadow-sm" : "text-zinc-500 hover:text-zinc-800"
              }`}
            >
              Executive View
            </button>
          </div>
        </div>
      </div>

      <div className="flex-1 overflow-y-auto bg-[#f6f6f3] px-5 py-6">
        <div className="mx-auto flex max-w-4xl flex-col gap-4">
          {messages.length === 0 ? (
            <div className="flex min-h-[300px] flex-col items-center justify-center text-center">
              <div className="mb-4 grid h-14 w-14 place-items-center rounded-2xl bg-zinc-950 text-white">
                <Sparkles className="h-6 w-6" />
              </div>
              <h3 className="text-xl font-semibold text-zinc-950">Ask EMMA anything</h3>
              <p className="mt-1 max-w-md text-sm text-zinc-500">
                Every number is computed by DuckDB, backed by a Proof Card, and grounded in your company KPIs and glossary.
              </p>
              <div className="mt-5 flex max-w-2xl flex-wrap justify-center gap-2">
                {SUGGESTIONS.map((s) => (
                  <button
                    key={s}
                    type="button"
                    onClick={() => submit(s)}
                    className="rounded-full border border-zinc-200 bg-white px-3.5 py-1.5 text-xs text-zinc-700 hover:border-zinc-400"
                  >
                    {s}
                  </button>
                ))}
              </div>
            </div>
          ) : (
            messages.map((m) => (
              <div key={m.id} className={`flex ${m.role === "user" ? "justify-end" : "justify-start"}`}>
                <div
                  className={`rounded-2xl px-4 py-3 text-sm ${
                    m.role === "user"
                      ? "max-w-[75%] bg-zinc-950 text-white"
                      : m.table?.length || m.chart
                        ? "w-full border border-zinc-200 bg-white text-zinc-900 shadow-sm"
                        : "max-w-[85%] border border-zinc-200 bg-white text-zinc-900 shadow-sm"
                  }`}
                >
                  <p className="whitespace-pre-wrap leading-relaxed">{m.content}</p>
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
                          className="rounded-full border border-zinc-200 bg-zinc-50 px-2.5 py-1 text-[11px] text-zinc-700 hover:border-zinc-400 hover:bg-white"
                        >
                          {f}
                        </button>
                      ))}
                    </div>
                  )}
                </div>
              </div>
            ))
          )}

          {sending && (
            <div className="flex justify-start">
              <div className="rounded-2xl border border-zinc-200 bg-white px-4 py-3 text-xs text-zinc-500 shadow-sm">
                Planning DuckDB query, verifying results, and building Proof Card...
              </div>
            </div>
          )}
        </div>
      </div>

      <div className="border-t border-zinc-200 bg-white px-5 py-3">
        <div className="mx-auto flex max-w-4xl items-end gap-2 rounded-2xl border border-zinc-300 bg-white p-2 focus-within:border-zinc-900">
          <textarea
            rows={2}
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                submit();
              }
            }}
            placeholder="Ask for EDA, visualizations, gap checks, or business strategy..."
            className="flex-1 resize-none border-0 bg-transparent px-2 text-sm text-zinc-900 outline-none placeholder:text-zinc-400"
          />
          <button
            type="button"
            disabled={sending || !input.trim()}
            onClick={() => submit()}
            className="grid h-10 w-10 place-items-center rounded-xl bg-zinc-950 text-white hover:bg-zinc-800 disabled:opacity-40"
            aria-label="Send"
          >
            <Send className="h-4 w-4" />
          </button>
        </div>
      </div>
    </div>
  );
}
