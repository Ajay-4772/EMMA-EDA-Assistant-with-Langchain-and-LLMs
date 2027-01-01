"use client";

import { useState } from "react";
import { AlertTriangle, CheckCircle2, ChevronDown, Code2 } from "lucide-react";
import type { ProofCardData } from "@/types";

export default function ProofCard({ proof }: { proof: ProofCardData }) {
  const [open, setOpen] = useState(false);

  return (
    <div className="mt-4 overflow-hidden rounded-2xl border border-claude-border/80 bg-[#f6f4ee]/70 text-xs backdrop-blur-md transition-colors hover:border-claude-border">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        className="flex w-full items-center justify-between gap-3 px-3.5 py-2.5 text-left text-claude-ink transition hover:bg-white/40"
      >
        <div className="flex flex-wrap items-center gap-2">
          <CheckCircle2 className="h-3.5 w-3.5 text-emerald-700" />
          <span className="font-medium tracking-tight">Verified Proof</span>
          <span className="rounded-full bg-white/80 px-2 py-0.5 font-mono text-[10px] text-claude-muted ring-1 ring-claude-border/70">
            {proof.provider} · {proof.model}
          </span>
          {proof.sql && (
            <span className="text-[11px] text-claude-muted">
              {proof.row_count.toLocaleString()} row{proof.row_count === 1 ? "" : "s"}
              {proof.total_dataset_rows ? ` of ${proof.total_dataset_rows.toLocaleString()}` : ""}
            </span>
          )}
          {proof.warnings.length > 0 && (
            <span className="inline-flex items-center gap-1 rounded-full bg-amber-100/80 px-2 py-0.5 text-[10px] font-medium text-amber-800">
              <AlertTriangle className="h-3 w-3" />
              {proof.warnings.length} caveat{proof.warnings.length === 1 ? "" : "s"}
            </span>
          )}
        </div>
        <ChevronDown
          className={`h-3.5 w-3.5 text-claude-muted transition-transform duration-300 ease-[cubic-bezier(0.22,1,0.36,1)] ${
            open ? "rotate-180" : "rotate-0"
          }`}
        />
      </button>

      <div
        className={`grid transition-all duration-300 ease-[cubic-bezier(0.22,1,0.36,1)] ${
          open ? "grid-rows-[1fr] opacity-100" : "grid-rows-[0fr] opacity-0"
        }`}
      >
        <div className="overflow-hidden">
          <div className="space-y-3 border-t border-claude-border/70 px-3.5 py-3">
            {proof.sql && (
              <div>
                <div className="mb-1.5 flex items-center gap-1.5 text-[11px] font-medium text-claude-muted">
                  <Code2 className="h-3.5 w-3.5" /> Executed DuckDB SQL (read-only sandbox)
                </div>
                <pre className="overflow-x-auto rounded-xl bg-[#1f1e1b] p-3 font-mono text-[11px] leading-relaxed text-[#f2efe8]">
                  {proof.sql}
                </pre>
              </div>
            )}

            {proof.warnings.length > 0 && (
              <div>
                <div className="mb-1 text-[11px] font-medium text-amber-900">Data Quality Caveats</div>
                <ul className="list-disc space-y-0.5 pl-4 text-amber-800">
                  {proof.warnings.map((w, i) => (
                    <li key={i}>{w}</li>
                  ))}
                </ul>
              </div>
            )}

            {proof.assumptions.length > 0 && (
              <div>
                <div className="mb-1 text-[11px] font-medium text-claude-muted">Assumptions</div>
                <ul className="list-disc space-y-0.5 pl-4 text-claude-muted">
                  {proof.assumptions.map((a, i) => (
                    <li key={i}>{a}</li>
                  ))}
                </ul>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
