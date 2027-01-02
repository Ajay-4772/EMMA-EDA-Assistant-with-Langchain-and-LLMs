"use client";

import { useState } from "react";
import { AlertTriangle, CheckCircle2, LayoutDashboard, Play, ShieldCheck, Trash2, Upload } from "lucide-react";
import { api } from "@/lib/api";
import type { ConnectorInfo, Dataset } from "@/types";
import ConfirmModal from "./ConfirmModal";
import DatasetDashboard from "./DatasetDashboard";
import DataTable from "./DataTable";

interface Props {
  workspaceId: string;
  dataset: Dataset | null;
  connectors: ConnectorInfo[];
  onDeleted: (datasetId: string) => void;
  onDatasetCreated: (ds: Dataset) => void;
  onUploadClick?: () => void;
}

export default function DataExplorer({
  workspaceId,
  dataset,
  connectors,
  onDeleted,
  onDatasetCreated,
  onUploadClick,
}: Props) {
  const [sql, setSql] = useState("SELECT * FROM data LIMIT 25");
  const [sqlRows, setSqlRows] = useState<Record<string, unknown>[]>([]);
  const [sqlError, setSqlError] = useState("");
  const [running, setRunning] = useState(false);

  // PostgreSQL read-only pushdown state (kept in memory only — never persisted)
  const [showPg, setShowPg] = useState(false);
  const [pgUrl, setPgUrl] = useState("");
  const [pgTables, setPgTables] = useState<string[]>([]);
  const [pgVersion, setPgVersion] = useState("");
  const [pgSql, setPgSql] = useState("SELECT 1 AS ok");
  const [pgRows, setPgRows] = useState<Record<string, unknown>[]>([]);
  const [pgError, setPgError] = useState("");
  const [pgBusy, setPgBusy] = useState(false);

  // Instant zero-cost DuckDB EDA report
  const [showDashboard, setShowDashboard] = useState(false);
  const [edaReport, setEdaReport] = useState<Awaited<ReturnType<typeof api.runEda>> | null>(null);
  const [edaBusy, setEdaBusy] = useState(false);
  const [edaError, setEdaError] = useState("");

  // 1-click deterministic data quality & threshold check
  const [qcResult, setQcResult] = useState<Awaited<ReturnType<typeof api.qualityCheck>> | null>(null);
  const [qcBusy, setQcBusy] = useState(false);
  const [qcError, setQcError] = useState("");

  async function handleRunQualityCheck() {
    if (!dataset) return;
    setQcBusy(true);
    setQcError("");
    try {
      const res = await api.qualityCheck(dataset.id);
      setQcResult(res);
    } catch (err) {
      setQcError(err instanceof Error ? err.message : "Quality check failed.");
    } finally {
      setQcBusy(false);
    }
  }

  async function handleRunEda() {
    if (!dataset) return;
    setEdaBusy(true);
    setEdaError("");
    try {
      const report = await api.runEda(dataset.id);
      setEdaReport(report);
      setTimeout(() => {
        document.getElementById("emma-eda-section")?.scrollIntoView({ behavior: "smooth", block: "start" });
      }, 60);
    } catch (err) {
      setEdaError(err instanceof Error ? err.message : "EDA failed.");
    } finally {
      setEdaBusy(false);
    }
  }

  // Unstructured log / text analyzer
  const [logName, setLogName] = useState("app_logs");
  const [logText, setLogText] = useState("");
  const [logBusy, setLogBusy] = useState(false);
  const [logError, setLogError] = useState("");

  async function handleAnalyzeText() {
    if (!logText.trim()) return;
    setLogBusy(true);
    setLogError("");
    try {
      const res = await api.analyzeText(workspaceId, logName.trim() || "app_logs", logText);
      if (res.dataset) onDatasetCreated(res.dataset);
      setLogText("");
    } catch (err) {
      setLogError(err instanceof Error ? err.message : "Text analysis failed.");
    } finally {
      setLogBusy(false);
    }
  }

  async function handlePgTest() {
    setPgBusy(true);
    setPgError("");
    try {
      const res = await api.testPostgres(pgUrl);
      setPgVersion(res.version);
      setPgTables(res.tables);
      if (res.tables[0]) setPgSql(`SELECT * FROM "${res.tables[0]}" LIMIT 25`);
    } catch (err) {
      setPgError(err instanceof Error ? err.message : "Connection failed.");
    } finally {
      setPgBusy(false);
    }
  }

  async function handlePgQuery() {
    setPgBusy(true);
    setPgError("");
    try {
      const res = await api.queryPostgres(pgUrl, pgSql);
      setPgRows(res.rows);
    } catch (err) {
      setPgError(err instanceof Error ? err.message : "Query failed.");
    } finally {
      setPgBusy(false);
    }
  }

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

  const [confirmDelete, setConfirmDelete] = useState(false);
  const [deleting, setDeleting] = useState(false);

  async function handleDeleteConfirmed() {
    if (!dataset) return;
    setDeleting(true);
    try {
      await api.deleteDataset(dataset.id);
      setConfirmDelete(false);
      onDeleted(dataset.id);
    } finally {
      setDeleting(false);
    }
  }

  if (!dataset) {
    return (
      <div className="w-full flex-1 space-y-6 overflow-y-auto px-8 pb-8 pt-16">
        <button
          type="button"
          onClick={onUploadClick}
          className="press flex w-full flex-col items-center justify-center rounded-xl border-2 border-dashed border-neutral-300 bg-white p-8 text-center transition hover:border-black hover:bg-neutral-50"
        >
          <Upload className="mb-2 h-6 w-6 text-neutral-600" />
          <h3 className="text-sm font-semibold text-black">Click to upload a dataset</h3>
          <p className="mt-1 text-xs text-neutral-500">
            CSV, TSV, Parquet, JSON/JSONL, and Excel via DuckDB.
          </p>
        </button>

        <div>
          <h3 className="mb-3 text-sm font-semibold text-black">Connectors</h3>
          <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
            {connectors.map((c) => (
              <div key={c.id} className="rounded-xl border border-neutral-200 bg-white p-4">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-sm font-medium text-black">{c.name}</span>
                  <span
                    className={`rounded-full px-2 py-0.5 text-[10px] font-medium ${
                      c.status === "ready" ? "bg-black text-white" : "bg-neutral-100 text-neutral-600"
                    }`}
                  >
                    {c.status === "ready" ? "Ready" : "Adapter"}
                  </span>
                </div>
                <p className="mt-1 text-[11px] text-neutral-500">{c.category} · {c.cost_tier}</p>
                <p className="mt-2 text-xs text-neutral-600">{c.description}</p>
                {c.id === "postgres" && (
                  <button
                    type="button"
                    onClick={() => setShowPg((v) => !v)}
                    className="press mt-3 rounded-lg bg-black px-3 py-1.5 text-[11px] font-medium text-white hover:bg-neutral-800"
                  >
                    {showPg ? "Hide console" : "Connect PostgreSQL"}
                  </button>
                )}
              </div>
            ))}
          </div>
        </div>

        {showPg && (
          <section className="animate-fade-up space-y-3 rounded-xl border border-neutral-200 bg-white p-5">
            <div>
              <h3 className="text-sm font-semibold text-black">PostgreSQL Read-Only Console</h3>
              <p className="text-xs text-neutral-500">
                Credentials stay in memory only for this session. All queries run inside a read-only transaction with SELECT/WITH enforcement.
              </p>
            </div>
            <div className="flex flex-wrap gap-2">
              <input
                type="password"
                value={pgUrl}
                onChange={(e) => setPgUrl(e.target.value)}
                placeholder="postgresql://readonly_user:pass@host:5432/dbname"
                className="min-w-[260px] flex-1 rounded-lg border border-neutral-300 px-3 py-2 font-mono text-xs outline-none focus:border-black"
              />
              <button
                type="button"
                disabled={pgBusy || !pgUrl.trim()}
                onClick={handlePgTest}
                className="press rounded-lg bg-black px-4 py-2 text-xs font-medium text-white hover:bg-neutral-800 disabled:opacity-40"
              >
                {pgBusy ? "Connecting..." : "Test & List Tables"}
              </button>
            </div>
            {pgVersion && (
              <p className="text-xs text-neutral-600">
                Connected: <span className="font-medium text-black">{pgVersion}</span>
                {pgTables.length > 0 ? ` · ${pgTables.length} table(s)` : ""}
              </p>
            )}
            {pgTables.length > 0 && (
              <div className="flex flex-wrap gap-1.5">
                {pgTables.map((t) => (
                  <button
                    key={t}
                    type="button"
                    onClick={() => setPgSql(`SELECT * FROM "${t}" LIMIT 25`)}
                    className="rounded-md bg-neutral-100 px-2.5 py-1 font-mono text-[11px] text-neutral-800 hover:bg-black hover:text-white"
                  >
                    {t}
                  </button>
                ))}
              </div>
            )}
            <textarea
              rows={3}
              value={pgSql}
              onChange={(e) => setPgSql(e.target.value)}
              className="w-full rounded-lg bg-black p-3 font-mono text-xs text-white outline-none"
            />
            <button
              type="button"
              disabled={pgBusy || !pgUrl.trim()}
              onClick={handlePgQuery}
              className="press inline-flex items-center gap-1.5 rounded-lg bg-black px-3.5 py-1.5 text-xs font-medium text-white hover:bg-neutral-800 disabled:opacity-40"
            >
              <Play className="h-3.5 w-3.5" /> Run Read-Only SQL
            </button>
            {pgError && <p className="rounded-lg bg-neutral-100 px-3 py-2 text-xs text-black">{pgError}</p>}
            {pgRows.length > 0 && <DataTable rows={pgRows} />}
          </section>
        )}

        <section className="space-y-3 rounded-xl border border-neutral-200 bg-white p-5">
          <div>
            <h3 className="text-sm font-semibold text-black">Analyze Logs / Unstructured Text</h3>
            <p className="text-xs text-neutral-500">
              Paste server logs, support tickets, or notes. EMMA extracts severity levels, normalized error signatures, and saves a DuckDB-queryable dataset.
            </p>
          </div>
          <input
            type="text"
            value={logName}
            onChange={(e) => setLogName(e.target.value)}
            placeholder="Dataset name (e.g. api_errors)"
            className="w-full max-w-xs rounded-lg border border-neutral-300 px-3 py-1.5 text-xs outline-none focus:border-black"
          />
          <textarea
            rows={4}
            value={logText}
            onChange={(e) => setLogText(e.target.value)}
            placeholder={"2027-01-01T10:00:01Z ERROR Payment timeout order=98123\n2027-01-01T10:00:04Z WARN Retrying webhook"}
            className="w-full rounded-lg border border-neutral-300 p-3 font-mono text-xs outline-none focus:border-black"
          />
          <button
            type="button"
            disabled={logBusy || !logText.trim()}
            onClick={handleAnalyzeText}
            className="press rounded-lg bg-black px-4 py-2 text-xs font-medium text-white hover:bg-neutral-800 disabled:opacity-40"
          >
            {logBusy ? "Extracting..." : "Extract & Save to DuckDB"}
          </button>
          {logError && <p className="rounded-lg bg-neutral-100 px-3 py-2 text-xs text-black">{logError}</p>}
        </section>
      </div>
    );
  }

  const profile = dataset.profile;
  const gaps = dataset.gaps || [];

  if (showDashboard) {
    return (
      <DatasetDashboard
        datasetId={dataset.id}
        datasetName={dataset.name}
        onBack={() => setShowDashboard(false)}
      />
    );
  }

  return (
    <div className="w-full flex-1 space-y-5 overflow-y-auto px-8 pb-8 pt-16">
      <div className="flex flex-wrap items-center justify-between gap-4 rounded-xl border border-neutral-200 bg-white p-5">
        <div>
          <h2 className="text-lg font-semibold text-black">{dataset.name}</h2>
          <p className="mt-0.5 text-xs text-neutral-500">
            {dataset.row_count.toLocaleString()} rows · {dataset.column_count} columns · {dataset.file_format.toUpperCase()}
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2.5">
          {onUploadClick && (
            <button
              type="button"
              onClick={onUploadClick}
              className="press inline-flex items-center gap-1.5 rounded-lg border border-neutral-200 bg-white px-3 py-2 text-xs font-medium text-black hover:border-black hover:bg-neutral-100"
            >
              <Upload className="h-3.5 w-3.5" />
              Upload new
            </button>
          )}
          <button
            type="button"
            onClick={() => setShowDashboard(true)}
            className="press inline-flex items-center gap-1.5 rounded-lg bg-black px-3.5 py-2 text-xs font-medium text-white hover:bg-neutral-800"
          >
            <LayoutDashboard className="h-3.5 w-3.5" />
            Dashboard
          </button>
          <button
            type="button"
            disabled={qcBusy}
            onClick={handleRunQualityCheck}
            className="press inline-flex items-center gap-1.5 rounded-lg border border-neutral-200 bg-white px-3.5 py-2 text-xs font-medium text-black hover:border-black hover:bg-neutral-100 disabled:opacity-40"
          >
            <ShieldCheck className="h-3.5 w-3.5" />
            {qcBusy ? "Checking..." : "Quality Check"}
          </button>
          <button
            type="button"
            disabled={edaBusy}
            onClick={handleRunEda}
            className="press rounded-lg border border-neutral-200 bg-white px-3.5 py-2 text-xs font-medium text-black hover:border-black hover:bg-neutral-100 disabled:opacity-40"
          >
            {edaBusy ? "Running EDA..." : "Run Full EDA"}
          </button>
          <div className="text-right">
            <div className="text-[11px] text-neutral-500">Health</div>
            <div className="text-2xl font-semibold leading-none text-black">{dataset.health_score}</div>
          </div>
          <button
            type="button"
            onClick={() => setConfirmDelete(true)}
            className="press rounded-lg border border-red-200 p-2 text-red-600 transition hover:bg-red-50 hover:text-red-700"
            title="Delete dataset"
            aria-label="Delete dataset"
          >
            <Trash2 className="h-4 w-4" />
          </button>
        </div>
      </div>

      <ConfirmModal
        open={confirmDelete}
        title="Delete dataset?"
        description={`"${dataset.name}" and its stored Parquet file will be permanently deleted.`}
        busy={deleting}
        onConfirm={handleDeleteConfirmed}
        onCancel={() => setConfirmDelete(false)}
      />

      {edaError && <p className="rounded-lg bg-neutral-100 px-3 py-2 text-xs text-black">{edaError}</p>}
      {qcError && <p className="rounded-lg border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-700">{qcError}</p>}

      {qcResult && (
        <section className="animate-fade-up space-y-3 rounded-xl border border-neutral-200 bg-white p-5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              {qcResult.status === "pass" ? (
                <CheckCircle2 className="h-4 w-4 text-emerald-700" />
              ) : (
                <AlertTriangle className="h-4 w-4 text-red-600" />
              )}
              <h3 className="text-sm font-semibold text-black">
                Data Quality Check — {qcResult.status === "pass" ? "Passed" : `${qcResult.alerts.length} Alert${qcResult.alerts.length === 1 ? "" : "s"}`}
              </h3>
            </div>
            <span className="text-xs text-neutral-500">
              Health {qcResult.health_score}/100 · Missing {qcResult.missing_percent}% · Duplicates {qcResult.duplicate_percent}%
            </span>
          </div>
          {qcResult.alerts.length > 0 ? (
            <ul className="space-y-1.5 text-xs">
              {qcResult.alerts.map((a, i) => (
                <li
                  key={i}
                  className="rounded-lg border border-red-200 bg-red-50 px-3 py-2 text-red-700"
                >
                  {a.message}
                </li>
              ))}
            </ul>
          ) : (
            <p className="rounded-lg bg-emerald-50 px-3 py-2 text-xs text-emerald-700">
              All quality thresholds passed ({qcResult.row_count.toLocaleString()} rows checked with 0 AI tokens).
            </p>
          )}
        </section>
      )}

      {edaReport && (
        <section id="emma-eda-section" className="animate-fade-up space-y-5 rounded-xl border border-neutral-200 bg-white p-5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-sm font-semibold text-black">Complete Statistical EDA Report</h3>
              <p className="text-[11px] text-neutral-500">
                Exact DuckDB calculations · Mean, Median, Mode, Quartiles, IQR, Variance, StdDev, Skewness, Kurtosis & IQR Outliers
              </p>
            </div>
            <span className="rounded-full bg-neutral-100 px-2.5 py-1 text-[11px] font-medium text-neutral-700">
              {edaReport.row_count.toLocaleString()} rows analyzed
            </span>
          </div>

          <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
            <div className="rounded-lg border border-neutral-200 bg-neutral-50 p-3">
              <div className="text-[10px] font-medium uppercase tracking-wider text-neutral-500">Rows</div>
              <div className="mt-0.5 text-lg font-semibold tabular-nums text-black">{edaReport.row_count.toLocaleString()}</div>
            </div>
            <div className="rounded-lg border border-neutral-200 bg-neutral-50 p-3">
              <div className="text-[10px] font-medium uppercase tracking-wider text-neutral-500">Numeric Cols</div>
              <div className="mt-0.5 text-lg font-semibold tabular-nums text-black">{edaReport.numeric_summary.length}</div>
            </div>
            <div className="rounded-lg border border-neutral-200 bg-neutral-50 p-3">
              <div className="text-[10px] font-medium uppercase tracking-wider text-neutral-500">Categorical Cols</div>
              <div className="mt-0.5 text-lg font-semibold tabular-nums text-black">{edaReport.top_categories.length}</div>
            </div>
            <div className="rounded-lg border border-neutral-200 bg-neutral-50 p-3">
              <div className="text-[10px] font-medium uppercase tracking-wider text-neutral-500">Correlations</div>
              <div className="mt-0.5 text-lg font-semibold tabular-nums text-black">{edaReport.correlations.length}</div>
            </div>
          </div>

          {edaReport.numeric_summary.length > 0 && (
            <div>
              <div className="mb-1.5 text-xs font-medium text-neutral-600">
                Descriptive Statistics (Mean, Median, Mode, Spread, Shape & Outliers)
              </div>
              <DataTable rows={edaReport.numeric_summary} maxHeight="max-h-96" />
            </div>
          )}

          {edaReport.correlations.length > 0 && (
            <div>
              <div className="mb-1.5 text-xs font-medium text-neutral-600">Top Correlations (Pearson r)</div>
              <DataTable rows={edaReport.correlations} maxHeight="max-h-60" />
            </div>
          )}

          {edaReport.top_categories.length > 0 && (
            <div>
              <div className="mb-2 text-xs font-medium text-neutral-600">Categorical Frequencies & Mode</div>
              <div className="grid gap-3 sm:grid-cols-2">
                {edaReport.top_categories.map((cat) => (
                  <div key={cat.column} className="rounded-lg border border-neutral-200 p-3 text-xs">
                    <div className="mb-2 flex items-center justify-between font-medium text-black">
                      <span>{cat.column}</span>
                      <span className="text-[11px] font-normal text-neutral-500">
                        {cat.distinct_count} distinct{cat.top_values[0] ? ` · Mode: ${String(cat.top_values[0].value)}` : ""}
                      </span>
                    </div>
                    <div className="space-y-1.5">
                      {cat.top_values.map((tv, idx) => (
                        <div key={idx} className="flex items-center justify-between gap-2">
                          <span className="truncate text-neutral-700">{String(tv.value)}</span>
                          <span className="shrink-0 font-mono text-[11px] text-neutral-500">
                            {tv.count.toLocaleString()} ({tv.percent}%)
                          </span>
                        </div>
                      ))}
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}
        </section>
      )}

      {gaps.length > 0 && (
        <section className="rounded-xl border border-neutral-200 bg-neutral-50 p-4">
          <div className="mb-3 text-sm font-semibold text-black">
            Gap Scanner ({gaps.length})
          </div>
          <div className="space-y-2">
            {gaps.map((gap, i) => (
              <div key={i} className="rounded-lg border border-neutral-200 bg-white p-3 text-xs">
                <div className="flex items-center gap-2">
                  <span
                    className={`rounded px-1.5 py-0.5 text-[10px] font-medium uppercase ${
                      gap.severity === "high" ? "bg-black text-white" : "bg-neutral-200 text-neutral-700"
                    }`}
                  >
                    {gap.severity}
                  </span>
                  <span className="font-medium text-black">{gap.title}</span>
                </div>
                <p className="mt-1 text-neutral-600">{gap.detail}</p>
                <p className="mt-1 text-neutral-500">{gap.recommendation}</p>
              </div>
            ))}
          </div>
        </section>
      )}

      {profile?.preview && (
        <section className="rounded-xl border border-neutral-200 bg-white p-4">
          <h3 className="text-sm font-semibold text-black">Preview (first 10 rows)</h3>
          <DataTable rows={profile.preview} />
        </section>
      )}

      <section className="rounded-xl border border-neutral-200 bg-white p-4">
        <div className="mb-2 flex items-center justify-between">
          <h3 className="text-sm font-semibold text-black">Read-Only DuckDB SQL</h3>
          <button
            type="button"
            onClick={runQuery}
            disabled={running}
            className="inline-flex items-center gap-1.5 rounded-lg bg-black px-3 py-1.5 text-xs font-medium text-white hover:bg-neutral-800 disabled:opacity-50"
          >
            <Play className="h-3.5 w-3.5" /> {running ? "Running..." : "Run"}
          </button>
        </div>
        <textarea
          rows={3}
          value={sql}
          onChange={(e) => setSql(e.target.value)}
          className="w-full rounded-lg bg-black p-3 font-mono text-xs text-white outline-none"
        />
        {sqlError && <p className="mt-2 rounded-lg bg-neutral-100 px-3 py-2 text-xs text-black">{sqlError}</p>}
        {sqlRows.length > 0 && <DataTable rows={sqlRows} />}
      </section>
    </div>
  );
}
