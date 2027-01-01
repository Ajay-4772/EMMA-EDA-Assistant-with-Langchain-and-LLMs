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
      <div className="space-y-6 p-6">
        <div className="rounded-2xl border border-dashed border-zinc-300 bg-white p-8 text-center">
          <Database className="mx-auto mb-2 h-8 w-8 text-zinc-400" />
          <h3 className="text-sm font-semibold text-zinc-900">Select or upload a dataset</h3>
          <p className="mt-1 text-xs text-zinc-500">Supports CSV, TSV, Parquet, JSON/JSONL, and Excel via out-of-core DuckDB.</p>
        </div>

        <div>
          <h3 className="mb-3 text-sm font-semibold text-zinc-900">Data Source Connectors (Free Adapter Layer)</h3>
          <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
            {connectors.map((c) => (
              <div key={c.id} className="rounded-2xl border border-zinc-200 bg-white p-4">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-sm font-medium text-zinc-900">{c.name}</span>
                  <span
                    className={`rounded-full px-2 py-0.5 text-[10px] font-medium ${
                      c.status === "ready" ? "bg-emerald-100 text-emerald-700" : "bg-zinc-100 text-zinc-600"
                    }`}
                  >
                    {c.status === "ready" ? "Ready" : "Adapter"}
                  </span>
                </div>
                <p className="mt-1 text-[11px] font-medium text-zinc-500">{c.category} · {c.cost_tier}</p>
                <p className="mt-2 text-xs text-zinc-600">{c.description}</p>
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
    <div className="space-y-5 overflow-y-auto p-6">
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-zinc-200 bg-white p-5">
        <div>
          <h2 className="text-lg font-semibold text-zinc-950">{dataset.name}</h2>
          <p className="text-xs text-zinc-500">
            {dataset.row_count.toLocaleString()} rows · {dataset.column_count} columns · {dataset.file_format.toUpperCase()} (DuckDB)
          </p>
        </div>
        <div className="flex items-center gap-4">
          <div className="text-right">
            <div className="text-[11px] text-zinc-500">Health Score</div>
            <div className={`text-2xl font-bold ${dataset.health_score >= 85 ? "text-emerald-600" : dataset.health_score >= 65 ? "text-amber-600" : "text-rose-600"}`}>
              {dataset.health_score}
            </div>
          </div>
          <button
            type="button"
            onClick={handleDelete}
            className="rounded-xl border border-zinc-200 p-2 text-zinc-500 hover:border-rose-200 hover:bg-rose-50 hover:text-rose-600"
            title="Delete dataset"
          >
            <Trash2 className="h-4 w-4" />
          </button>
        </div>
      </div>

      {gaps.length > 0 && (
        <section className="rounded-2xl border border-amber-200 bg-amber-50/60 p-4">
          <div className="mb-3 flex items-center gap-2 text-sm font-semibold text-amber-900">
            <AlertTriangle className="h-4 w-4" /> Automated Gap Scanner ({gaps.length} finding{gaps.length === 1 ? "" : "s"})
          </div>
          <div className="space-y-2">
            {gaps.map((gap, i) => (
              <div key={i} className="rounded-xl border border-amber-200/80 bg-white p-3 text-xs">
                <div className="flex items-center gap-2">
                  <span
                    className={`rounded px-1.5 py-0.5 text-[10px] font-semibold uppercase ${
                      gap.severity === "high"
                        ? "bg-rose-100 text-rose-700"
                        : gap.severity === "medium"
                          ? "bg-amber-100 text-amber-800"
                          : "bg-zinc-100 text-zinc-600"
                    }`}
                  >
                    {gap.severity}
                  </span>
                  <span className="font-semibold text-zinc-900">{gap.title}</span>
                </div>
                <p className="mt-1 text-zinc-600">{gap.detail}</p>
                <p className="mt-1 text-zinc-500"><span className="font-medium">Next step:</span> {gap.recommendation}</p>
              </div>
            ))}
          </div>
        </section>
      )}

      {profile?.preview && (
        <section className="rounded-2xl border border-zinc-200 bg-white p-4">
          <h3 className="text-sm font-semibold text-zinc-900">Data Preview (first 10 rows)</h3>
          <DataTable rows={profile.preview} />
        </section>
      )}

      <section className="rounded-2xl border border-zinc-200 bg-white p-4">
        <div className="mb-2 flex items-center justify-between">
          <h3 className="text-sm font-semibold text-zinc-900">Read-Only DuckDB SQL Console</h3>
          <button
            type="button"
            onClick={runQuery}
            disabled={running}
            className="inline-flex items-center gap-1.5 rounded-lg bg-zinc-950 px-3 py-1.5 text-xs font-medium text-white hover:bg-zinc-800 disabled:opacity-50"
          >
            <Play className="h-3.5 w-3.5" /> {running ? "Running..." : "Run SQL"}
          </button>
        </div>
        <textarea
          rows={3}
          value={sql}
          onChange={(e) => setSql(e.target.value)}
          className="w-full rounded-xl bg-zinc-950 p-3 font-mono text-xs text-zinc-100 outline-none"
        />
        {sqlError && <p className="mt-2 rounded-lg bg-rose-50 px-3 py-2 text-xs text-rose-700">{sqlError}</p>}
        {sqlRows.length > 0 && <DataTable rows={sqlRows} />}
      </section>
    </div>
  );
}
