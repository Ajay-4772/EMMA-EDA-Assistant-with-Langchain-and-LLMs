"use client";

import { useState } from "react";
import { AlertTriangle, CheckCircle2, ChevronDown, ChevronRight, Code2 } from "lucide-react";
import type { ProofCardData } from "@/types";

export default function ProofCard({ proof }: { proof: ProofCardData }) {
  const [open, setOpen] = useState(false);

  return (
    <div className="mt-3 rounded-xl border border-zinc-200 bg-zinc-50/90 text-xs">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        className="flex w-full items-center justify-between gap-2 px-3 py-2 text-left text-zinc-700 hover:bg-zinc-100/80"
      >
        <div className="flex flex-wrap items-center gap-2">
          <CheckCircle2 className="h-3.5 w-3.5 text-emerald-600" />
          <span className="font-medium">Verified Proof</span>
          <span className="rounded bg-zinc-200/80 px-1.5 py-0.5 font-mono text-[10px] text-zinc-700">
            {proof.provider} / {proof.model}
          </span>
          {proof.sql && (
            <span className="text-zinc-500">
              {proof.row_count.toLocaleString()} row{proof.row_count === 1 ? "" : "s"}
              {proof.total_dataset_rows ? ` of ${proof.total_dataset_rows.toLocaleString()}` : ""}
            </span>
          )}
          {proof.warnings.length > 0 && (
            <span className="inline-flex items-center gap-1 rounded bg-amber-100 px-1.5 py-0.5 text-[10px] font-medium text-amber-800">
              <AlertTriangle className="h-3 w-3" />
              {proof.warnings.length} caveat{proof.warnings.length === 1 ? "" : "s"}
            </span>
          )}
        </div>
        {open ? <ChevronDown className="h-3.5 w-3.5 text-zinc-400" /> : <ChevronRight className="h-3.5 w-3.5 text-zinc-400" />}
      </button>

      {open && (
        <div className="space-y-2.5 border-t border-zinc-200 px-3 py-2.5">
          {proof.sql && (
            <div>
              <div className="mb-1 flex items-center gap-1 font-medium text-zinc-600">
                <Code2 className="h-3.5 w-3.5" /> Executed DuckDB SQL (read-only sandbox)
              </div>
              <pre className="overflow-x-auto rounded-lg bg-zinc-950 p-2.5 font-mono text-[11px] leading-relaxed text-zinc-100">
                {proof.sql}
              </pre>
            </div>
          )}

          {proof.warnings.length > 0 && (
            <div>
              <div className="mb-1 font-medium text-amber-800">Data Quality Warnings</div>
              <ul className="list-disc space-y-0.5 pl-4 text-amber-900">
                {proof.warnings.map((w, i) => (
                  <li key={i}>{w}</li>
                ))}
              </ul>
            </div>
          )}

          {proof.assumptions.length > 0 && (
            <div>
              <div className="mb-1 font-medium text-zinc-600">Assumptions</div>
              <ul className="list-disc space-y-0.5 pl-4 text-zinc-600">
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
