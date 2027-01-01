"use client";

import { useState } from "react";
import { AlertTriangle, Database, Play, Trash2 } from "lucide-react";
import { api } from "@/lib/api";
import type { ConnectorInfo, Dataset } from "@/types";
import DataTable from "./DataTable";

interface Props {
  dataset: Dataset | null;
  connectors: ConnectorInfo[];
  onDeleted: (datasetId: string) => void;
}

export default function DataExplorer({ dataset, connectors, onDeleted }: Props) {
  const [sql, setSql] = useState("SELECT * FROM data LIMIT 25");
  const [sqlRows, setSqlRows] = useState<Record<string, unknown>[]>([]);
  const [sqlError, setSqlError] = useState("");
  const [running, setRunning] = useState(false);

  async function runQuery() {
    if (!dataset) return;
    setRunning(true);
    setSqlError("");
    try {
      const res = await api.runSql(dataset.id, sql);
      setSqlRows(res.rows);
    } catch (err) {
      setSqlError(err instanceof Error ? err.message : "Query failed.");
    } finally {
      setRunning(false);
    }
  }

  async function handleDelete() {
    if (!dataset) return;
    await api.deleteDataset(dataset.id);
    onDeleted(dataset.id);
  }

  if (!dataset) {
    return (
      <div className="mx-auto w-full max-w-5xl space-y-7 overflow-y-auto p-6 sm:p-8">
        <div className="glass-card animate-fade-up rounded-[28px] border border-dashed border-claude-border p-10 text-center">
          <div className="mx-auto mb-3 grid h-12 w-12 place-items-center rounded-2xl bg-[#efece4] text-claude-accent">
            <Database className="h-5 w-5" />
          </div>
          <h3 className="font-serif text-xl font-medium text-claude-ink">Select or upload a dataset</h3>
          <p className="mt-1.5 text-xs text-claude-muted">
            Supports CSV, TSV, Parquet, JSON/JSONL, and Excel via out-of-core DuckDB.
          </p>
        </div>

        <div>
          <h3 className="mb-3.5 font-serif text-lg font-medium text-claude-ink">
            Data Source Connectors
          </h3>
          <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
            {connectors.map((c, idx) => (
              <div
                key={c.id}
                style={{ animationDelay: `${idx * 45}ms` }}
                className="glass-card animate-fade-up rounded-2xl p-4"
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="text-sm font-medium text-claude-ink">{c.name}</span>
                  <span
                    className={`rounded-full px-2 py-0.5 text-[10px] font-medium ${
                      c.status === "ready"
                        ? "bg-emerald-100/80 text-emerald-800"
                        : "bg-[#efece4] text-claude-muted"
                    }`}
                  >
                    {c.status === "ready" ? "Ready" : "Adapter"}
                  </span>
                </div>
                <p className="mt-1 text-[11px] font-medium text-claude-muted">
                  {c.category} · {c.cost_tier}
                </p>
                <p className="mt-2 text-xs leading-relaxed text-claude-ink/80">{c.description}</p>
              </div>
            ))}
          </div>
        </div>
      </div>
    );
  }

  const profile = dataset.profile;
  const gaps = dataset.gaps || [];

  return (
    <div className="mx-auto w-full max-w-5xl space-y-5 overflow-y-auto p-6 sm:p-8">
      <div className="glass-card animate-fade-up flex flex-wrap items-center justify-between gap-4 rounded-[24px] p-5">
        <div>
          <h2 className="font-serif text-2xl font-medium text-claude-ink">{dataset.name}</h2>
          <p className="mt-0.5 text-xs text-claude-muted">
            {dataset.row_count.toLocaleString()} rows · {dataset.column_count} columns · {dataset.file_format.toUpperCase()} (DuckDB)
          </p>
        </div>
        <div className="flex items-center gap-4">
          <div className="text-right">
            <div className="text-[11px] text-claude-muted">Health Score</div>
            <div
              className={`font-serif text-3xl font-medium leading-none ${
                dataset.health_score >= 85
                  ? "text-emerald-700"
                  : dataset.health_score >= 65
                    ? "text-amber-700"
                    : "text-rose-700"
              }`}
            >
              {dataset.health_score}
            </div>
          </div>
          <button
            type="button"
            onClick={handleDelete}
            className="btn-morph rounded-xl border border-claude-border bg-white/70 p-2 text-claude-muted hover:border-rose-200 hover:bg-rose-50 hover:text-rose-600"
            title="Delete dataset"
          >
            <Trash2 className="h-4 w-4" />
          </button>
        </div>
      </div>

      {gaps.length > 0 && (
        <section className="animate-fade-up rounded-[24px] border border-amber-200/80 bg-amber-50/55 p-5 backdrop-blur-md">
          <div className="mb-3 flex items-center gap-2 font-serif text-base font-medium text-amber-950">
            <AlertTriangle className="h-4 w-4 text-amber-700" />
            Automated Gap Scanner ({gaps.length} finding{gaps.length === 1 ? "" : "s"})
          </div>
          <div className="space-y-2.5">
            {gaps.map((gap, i) => (
              <div key={i} className="glass-card rounded-2xl p-3.5 text-xs">
                <div className="flex items-center gap-2">
                  <span
                    className={`rounded-full px-2 py-0.5 text-[10px] font-semibold uppercase ${
                      gap.severity === "high"
                        ? "bg-rose-100 text-rose-700"
                        : gap.severity === "medium"
                          ? "bg-amber-100 text-amber-800"
                          : "bg-[#efece4] text-claude-muted"
                    }`}
                  >
                    {gap.severity}
                  </span>
                  <span className="font-semibold text-claude-ink">{gap.title}</span>
                </div>
                <p className="mt-1.5 text-claude-ink/80">{gap.detail}</p>
                <p className="mt-1 text-claude-muted">
                  <span className="font-medium text-claude-ink/80">Next step:</span> {gap.recommendation}
                </p>
              </div>
            ))}
          </div>
        </section>
      )}

      {profile?.preview && (
        <section className="glass-card animate-fade-up rounded-[24px] p-5">
          <h3 className="font-serif text-base font-medium text-claude-ink">Data Preview (first 10 rows)</h3>
          <DataTable rows={profile.preview} />
        </section>
      )}

      <section className="glass-card animate-fade-up rounded-[24px] p-5">
        <div className="mb-3 flex items-center justify-between">
          <h3 className="font-serif text-base font-medium text-claude-ink">Read-Only DuckDB SQL Console</h3>
          <button
            type="button"
            onClick={runQuery}
            disabled={running}
            className="btn-morph inline-flex items-center gap-1.5 rounded-full bg-claude-ink px-4 py-1.5 text-xs font-medium text-[#fcfbf8] hover:bg-[#32302b] disabled:opacity-50"
          >
            <Play className="h-3.5 w-3.5" /> {running ? "Running…" : "Run SQL"}
          </button>
        </div>
        <textarea
          rows={3}
          value={sql}
          onChange={(e) => setSql(e.target.value)}
          className="w-full rounded-2xl bg-[#1f1e1b] p-3.5 font-mono text-xs text-[#f2efe8] outline-none ring-1 ring-black/10 focus:ring-claude-accent/50"
        />
        {sqlError && <p className="mt-2.5 rounded-xl bg-rose-50 px-3 py-2 text-xs text-rose-700">{sqlError}</p>}
        {sqlRows.length > 0 && <DataTable rows={sqlRows} />}
      </section>
    </div>
  );
}
