"use client";

import { useState } from "react";
import { ArrowUp, Download, Sparkles } from "lucide-react";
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
      {/* Subtle contextual sub-bar */}
      <div className="flex items-center justify-between gap-4 border-b border-claude-border/60 px-6 py-2.5">
        <div className="min-w-0">
          <div className="truncate text-xs font-medium text-claude-ink">
            {dataset ? dataset.name : "Business Discussion & Strategy"}
          </div>
          <div className="truncate text-[11px] text-claude-muted">
            {dataset
              ? `${dataset.row_count.toLocaleString()} rows · Health ${dataset.health_score}/100 · Read-only DuckDB sandbox`
              : "Grounded in your Company Context & KPI glossary"}
          </div>
        </div>

        <div className="flex shrink-0 items-center gap-2.5">
          {chatId && messages.length > 0 && (
            <a
              href={api.exportChatUrl(chatId)}
              className="btn-morph inline-flex items-center gap-1.5 rounded-full border border-claude-border bg-white/75 px-3 py-1.5 text-xs font-medium text-claude-ink backdrop-blur-md hover:border-claude-accent/40 hover:bg-white"
              title="Download reproducible Markdown Decision Memo"
            >
              <Download className="h-3.5 w-3.5" /> Export Memo
            </a>
          )}

          {/* Morphing Analyst / Executive switch */}
          <div className="relative grid grid-cols-2 rounded-full border border-claude-border/80 bg-[#efece4]/70 p-0.5 text-[11px] backdrop-blur-md">
            <div
              className="pointer-events-none absolute bottom-0.5 top-0.5 w-[calc(50%-2px)] rounded-full bg-white shadow-sm transition-transform duration-300 ease-[cubic-bezier(0.22,1,0.36,1)]"
              style={{ transform: mode === "analyst" ? "translateX(2px)" : "translateX(calc(100% + 2px))" }}
            />
            <button
              type="button"
              onClick={() => onModeChange("analyst")}
              className={`relative z-10 rounded-full px-3 py-1 font-medium transition-colors ${
                mode === "analyst" ? "text-claude-ink" : "text-claude-muted hover:text-claude-ink"
              }`}
            >
              Analyst
            </button>
            <button
              type="button"
              onClick={() => onModeChange("executive")}
              className={`relative z-10 rounded-full px-3 py-1 font-medium transition-colors ${
                mode === "executive" ? "text-claude-ink" : "text-claude-muted hover:text-claude-ink"
              }`}
            >
              Executive
            </button>
          </div>
        </div>
      </div>

      {/* Editorial conversation stream */}
      <div className="flex-1 overflow-y-auto px-5 py-8 sm:px-8">
        <div className="mx-auto flex max-w-3xl flex-col gap-6">
          {messages.length === 0 ? (
            <div className="animate-fade-up flex min-h-[380px] flex-col items-center justify-center text-center">
              <div className="mb-5 grid h-14 w-14 place-items-center rounded-[20px] bg-claude-accent text-white shadow-lg shadow-claude-accent/25 transition-transform duration-500 hover:scale-105">
                <Sparkles className="h-6 w-6" />
              </div>
              <h2 className="font-serif text-4xl font-normal tracking-tight text-claude-ink sm:text-[42px]">
                How can we explore today?
              </h2>
              <p className="mt-3 max-w-md text-sm leading-relaxed text-claude-muted">
                Every number is verified in DuckDB, framed around your company KPIs, and backed by an inspectable Proof Card.
              </p>
              <div className="mt-7 grid w-full max-w-2xl gap-2.5 sm:grid-cols-2">
                {SUGGESTIONS.map((s, idx) => (
                  <button
                    key={s}
                    type="button"
                    onClick={() => submit(s)}
                    style={{ animationDelay: `${idx * 60}ms` }}
                    className="glass-card btn-morph animate-fade-up rounded-2xl px-4 py-3 text-left text-xs leading-relaxed text-claude-ink/90 hover:-translate-y-0.5"
                  >
                    {s}
                  </button>
                ))}
              </div>
            </div>
          ) : (
            messages.map((m) => (
              <div
                key={m.id}
                className={`animate-fade-up flex ${m.role === "user" ? "justify-end" : "justify-start"}`}
              >
                {m.role === "user" ? (
                  <div className="max-w-[78%] rounded-[22px] rounded-br-md border border-claude-border/80 bg-[#ece8de]/90 px-4 py-3 text-sm leading-relaxed text-claude-ink shadow-sm backdrop-blur-md">
                    <p className="whitespace-pre-wrap">{m.content}</p>
                  </div>
                ) : (
                  <div className={`w-full ${m.table?.length || m.chart ? "max-w-full" : "max-w-[92%]"}`}>
                    <div className="mb-1.5 flex items-center gap-2 text-[11px] font-medium text-claude-muted">
                      <span className="inline-block h-2 w-2 rounded-full bg-claude-accent" />
                      <span className="font-serif text-sm text-claude-ink">EMMA</span>
                      <span className="rounded-full bg-white/70 px-2 py-0.5 text-[10px] capitalize ring-1 ring-claude-border/70">
                        {m.mode} view
                      </span>
                    </div>
                    <div className="glass-card rounded-[24px] p-5">
                      <p className="whitespace-pre-wrap font-serif text-[16px] leading-[1.7] text-claude-ink">
                        {m.content}
                      </p>
                      {m.chart && <EChartView spec={m.chart} />}
                      {m.table && m.table.length > 0 && <DataTable rows={m.table} />}
                      {m.proof && <ProofCard proof={m.proof} />}
                      {m.followups?.length > 0 && (
                        <div className="mt-4 flex flex-wrap gap-2">
                          {m.followups.map((f, i) => (
                            <button
                              key={i}
                              type="button"
                              onClick={() => submit(f)}
                              className="btn-morph rounded-full border border-claude-border bg-white/75 px-3 py-1 text-[11px] text-claude-muted hover:border-claude-accent/50 hover:bg-white hover:text-claude-ink"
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
            <div className="animate-fade-in flex items-center gap-3 px-1">
              <div className="h-2.5 w-2.5 animate-liquid-pulse rounded-full bg-claude-accent" />
              <span className="font-serif text-sm italic text-claude-muted">
                Thinking, querying DuckDB, and building Proof Card…
              </span>
            </div>
          )}
        </div>
      </div>

      {/* Floating liquid-glass composer */}
      <div className="px-5 pb-5 pt-2 sm:px-8">
        <div className="glass-composer mx-auto flex max-w-3xl items-end gap-3 rounded-[26px] p-2.5 pl-4">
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
            placeholder="Ask for EDA, visualizations, gap checks, or business strategy…"
            className="flex-1 resize-none border-0 bg-transparent py-1 text-[15px] leading-relaxed text-claude-ink outline-none placeholder:text-claude-muted/65"
          />
          <button
            type="button"
            disabled={sending || !input.trim()}
            onClick={() => submit()}
            className="btn-morph grid h-10 w-10 shrink-0 place-items-center rounded-2xl bg-claude-accent text-white shadow-sm shadow-claude-accent/25 hover:bg-claude-accent-dark disabled:cursor-not-allowed disabled:bg-claude-border disabled:text-claude-muted disabled:shadow-none"
            aria-label="Send message"
          >
            <ArrowUp className="h-4 w-4" />
          </button>
        </div>
        <p className="mt-2 text-center text-[10px] text-claude-muted/75">
          EMMA computes numbers with read-only DuckDB SQL. Verify assumptions in the Proof Card.
        </p>
      </div>
    </div>
  );
}
