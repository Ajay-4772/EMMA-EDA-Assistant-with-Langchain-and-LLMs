"use client";

import { useState } from "react";
import { Check, ChevronRight, Copy } from "lucide-react";
import type { ProofCardData } from "@/types";

export default function ProofCard({ proof }: { proof: ProofCardData }) {
  const [open, setOpen] = useState(false);
  const [copied, setCopied] = useState(false);

  async function copySql() {
    if (!proof.sql) return;
    await navigator.clipboard.writeText(proof.sql);
    setCopied(true);
    setTimeout(() => setCopied(false), 1500);
  }

  const summaryParts: string[] = [];
  if (typeof proof.execution_ms === "number") {
    summaryParts.push(`${Math.round(proof.execution_ms)} ms`);
  }
  if (proof.sql) {
    summaryParts.push(`${proof.row_count.toLocaleString()} row${proof.row_count === 1 ? "" : "s"}`);
  }

  return (
    <div className="mt-2 text-xs">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        className="group inline-flex items-center gap-1.5 rounded-md py-1 text-[11px] text-neutral-500 transition hover:text-black"
        aria-expanded={open}
      >
        <ChevronRight
          className={`h-3.5 w-3.5 transition-transform duration-200 ${open ? "rotate-90" : ""}`}
        />
        <span className="font-medium">
          Execution flow{summaryParts.length > 0 ? ` · ${summaryParts.join(" · ")}` : ""}
        </span>
      </button>

      {open && (
        <div className="animate-fade-in mt-1.5 space-y-2.5 border-l-2 border-neutral-200 pl-3.5 text-[11px] text-neutral-600">
          {proof.sql && (
            <div>
              <div className="mb-1 flex items-center justify-between text-[10px] font-medium uppercase tracking-wider text-neutral-400">
                <span>Query</span>
                <button
                  type="button"
                  onClick={copySql}
                  className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 normal-case tracking-normal text-neutral-500 hover:bg-neutral-100 hover:text-black"
                >
                  {copied ? <Check className="h-3 w-3" /> : <Copy className="h-3 w-3" />}
                  {copied ? "Copied" : "Copy"}
                </button>
              </div>
              <pre className="overflow-x-auto rounded-lg bg-neutral-100 p-2.5 font-mono text-[11px] leading-relaxed text-neutral-800">
                {proof.sql}
              </pre>
            </div>
          )}

          {proof.warnings.length > 0 && (
            <div className="space-y-0.5">
              <div className="text-[10px] font-medium uppercase tracking-wider text-neutral-400">Notes</div>
              <ul className="list-disc space-y-0.5 pl-4 text-neutral-600">
                {proof.warnings.map((w, i) => (
                  <li key={i}>{w}</li>
                ))}
              </ul>
            </div>
          )}

          {proof.assumptions.length > 0 && (
            <div className="space-y-0.5">
              <div className="text-[10px] font-medium uppercase tracking-wider text-neutral-400">Assumptions</div>
              <ul className="list-disc space-y-0.5 pl-4 text-neutral-600">
                {proof.assumptions.map((a, i) => (
                  <li key={i}>{a}</li>
                ))}
              </ul>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
