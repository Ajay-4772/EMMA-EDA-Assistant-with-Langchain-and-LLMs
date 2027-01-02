"use client";

import { useState } from "react";
import { Check, ChevronDown, Code2, Copy } from "lucide-react";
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

  return (
    <div className="mt-3 overflow-hidden rounded-xl border border-neutral-200 bg-neutral-50 text-xs">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        className="flex w-full items-center justify-between gap-2 px-3 py-2 text-left text-neutral-800 hover:bg-neutral-100"
      >
        <div className="flex flex-wrap items-center gap-2">
          <span className="font-medium text-black">Execution Evidence</span>
          <span className="font-mono text-[10px] text-neutral-500">
            {proof.provider} / {proof.model}
          </span>
          {proof.sql && (
            <span className="text-[11px] text-neutral-500">
              {proof.row_count.toLocaleString()} row{proof.row_count === 1 ? "" : "s"}
              {typeof proof.execution_ms === "number" ? ` · ${proof.execution_ms.toFixed(1)} ms` : ""}
            </span>
          )}
          {proof.sql && typeof proof.exact === "boolean" && (
            <span className="rounded border border-neutral-300 px-1.5 py-0.5 text-[10px] font-medium text-neutral-700">
              {proof.exact ? "Exact" : "Truncated"}
            </span>
          )}
          {proof.warnings.length > 0 && (
            <span className="rounded bg-black px-1.5 py-0.5 text-[10px] font-medium text-white">
              {proof.warnings.length} caveat{proof.warnings.length === 1 ? "" : "s"}
            </span>
          )}
        </div>
        <ChevronDown className={`h-3.5 w-3.5 text-neutral-500 transition-transform ${open ? "rotate-180" : ""}`} />
      </button>

      <div
        className={`grid transition-all duration-250 ease-[cubic-bezier(0.22,1,0.36,1)] ${
          open ? "grid-rows-[1fr] opacity-100" : "grid-rows-[0fr] opacity-0"
        }`}
      >
        <div className="overflow-hidden">
          <div className="space-y-2.5 border-t border-neutral-200 px-3 py-2.5">
            {proof.sql && (
              <div>
                <div className="mb-1 flex items-center justify-between text-[11px] font-medium text-neutral-600">
                  <span className="flex items-center gap-1">
                    <Code2 className="h-3.5 w-3.5" /> DuckDB SQL
                  </span>
                  <button
                    type="button"
                    onClick={copySql}
                    className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[10px] font-medium text-neutral-600 hover:bg-neutral-200 hover:text-black"
                  >
                    {copied ? <Check className="h-3 w-3" /> : <Copy className="h-3 w-3" />}
                    {copied ? "Copied" : "Copy"}
                  </button>
                </div>
                <pre className="overflow-x-auto rounded-lg bg-black p-2.5 font-mono text-[11px] leading-relaxed text-white">
                  {proof.sql}
                </pre>
              </div>
            )}
            {proof.warnings.length > 0 && (
              <div>
                <div className="mb-1 text-[11px] font-medium text-black">Caveats</div>
                <ul className="list-disc space-y-0.5 pl-4 text-neutral-700">
                  {proof.warnings.map((w, i) => (
                    <li key={i}>{w}</li>
                  ))}
                </ul>
              </div>
            )}
            {proof.assumptions.length > 0 && (
              <div>
                <div className="mb-1 text-[11px] font-medium text-neutral-600">Assumptions</div>
                <ul className="list-disc space-y-0.5 pl-4 text-neutral-600">
                  {proof.assumptions.map((a, i) => (
                    <li key={i}>{a}</li>
                  ))}
                </ul>
              </div>
            )}
            {(proof.referenced_columns?.length || proof.dataset_sha256) && (
              <div className="flex flex-wrap items-center gap-2 border-t border-neutral-200 pt-2 text-[10px] text-neutral-500">
                {proof.referenced_columns && proof.referenced_columns.length > 0 && (
                  <span>
                    Columns: <span className="font-mono text-neutral-700">{proof.referenced_columns.join(", ")}</span>
                  </span>
                )}
                {proof.dataset_sha256 && (
                  <span className="font-mono">SHA-256: {proof.dataset_sha256.slice(0, 12)}</span>
                )}
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
