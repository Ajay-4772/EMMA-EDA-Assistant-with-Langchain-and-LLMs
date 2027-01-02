"use client";

import { useEffect, useState } from "react";
import { ArrowLeft, Check, Copy, Download, FileCode2, FileSpreadsheet, FileText, Printer } from "lucide-react";
import { api } from "@/lib/api";
import EChartView from "./EChartView";
import VisualizationStudio from "./VisualizationStudio";

type DashboardData = Awaited<ReturnType<typeof api.getDatasetDashboard>>;

interface Props {
  datasetId: string;
  datasetName: string;
  onBack: () => void;
}

export default function DatasetDashboard({ datasetId, datasetName, onBack }: Props) {
  const [data, setData] = useState<DashboardData | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [exportOpen, setExportOpen] = useState(false);
  const [copied, setCopied] = useState(false);
  const [selectedTypes, setSelectedTypes] = useState<string[]>([]);
  const [showKpis, setShowKpis] = useState(true);
  const [showTakeaways, setShowTakeaways] = useState(true);
  const [showSummaryTable, setShowSummaryTable] = useState(true);

  const availableTypes = Array.from(new Set((data?.charts || []).map((c) => c.type)));
  const visibleCharts =
    selectedTypes.length === 0
      ? data?.charts || []
      : (data?.charts || []).filter((c) => selectedTypes.includes(c.type));

  function toggleChartType(type: string) {
    setSelectedTypes((prev) =>
      prev.includes(type) ? prev.filter((t) => t !== type) : [...prev, type]
    );
  }

  useEffect(() => {
    setLoading(true);
    setError("");
    api
      .getDatasetDashboard(datasetId)
      .then((res) => setData(res))
      .catch((err) => setError(err instanceof Error ? err.message : "Failed to build dashboard."))
      .finally(() => setLoading(false));
  }, [datasetId]);

  async function copySlideSummary() {
    if (!data) return;
    const lines = [
      `${data.dataset_name} — Executive Summary`,
      "",
      ...data.kpis.map((k) => `- ${k.label}: ${k.value} (${k.sub})`),
      "",
      "Key Takeaways:",
      ...data.takeaways.map((t) => `- ${t}`),
    ];
    await navigator.clipboard.writeText(lines.join("\n"));
    setCopied(true);
    setExportOpen(false);
    setTimeout(() => setCopied(false), 1800);
  }

  if (loading) {
    return (
      <div className="flex flex-1 flex-col items-center justify-center gap-3 p-10 text-sm text-neutral-500">
        <div className="flex items-center gap-1.5">
          <span className="h-2 w-2 animate-dot-pulse rounded-full bg-black" style={{ animationDelay: "0ms" }} />
          <span className="h-2 w-2 animate-dot-pulse rounded-full bg-black" style={{ animationDelay: "180ms" }} />
          <span className="h-2 w-2 animate-dot-pulse rounded-full bg-black" style={{ animationDelay: "360ms" }} />
        </div>
        <span>Building executive dashboard for {datasetName}...</span>
      </div>
    );
  }

  if (error || !data) {
    return (
      <div className="flex flex-1 flex-col items-center justify-center gap-3 p-10 text-center">
        <p className="text-sm text-neutral-700">{error || "Could not generate dashboard."}</p>
        <button
          type="button"
          onClick={onBack}
          className="press inline-flex items-center gap-1.5 rounded-lg border border-neutral-200 px-3.5 py-2 text-xs font-medium text-black hover:bg-neutral-100"
        >
          <ArrowLeft className="h-3.5 w-3.5" /> Back to Explorer
        </button>
      </div>
    );
  }

  return (
    <div className="w-full flex-1 space-y-5 overflow-y-auto px-6 pb-10 pt-5 sm:px-8">
      {/* Header bar */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-neutral-200 pb-4 print:border-0">
        <div className="flex min-w-0 items-center gap-3">
          <button
            type="button"
            onClick={onBack}
            className="press inline-flex shrink-0 items-center gap-1.5 rounded-lg border border-neutral-200 bg-white px-2.5 py-1.5 text-xs font-medium text-neutral-800 hover:bg-neutral-100 hover:text-black print:hidden"
          >
            <ArrowLeft className="h-3.5 w-3.5" /> Explorer
          </button>
          <div className="min-w-0">
            <h2 className="truncate text-lg font-semibold tracking-tight text-black">{data.dataset_name}</h2>
            <p className="text-[11px] text-neutral-500">
              Executive Dashboard · {data.row_count.toLocaleString()} rows · {data.column_count} cols · Exact DuckDB math
            </p>
          </div>
        </div>

        <div className="relative flex items-center gap-2 print:hidden">
          <button
            type="button"
            onClick={copySlideSummary}
            className="press inline-flex items-center gap-1.5 rounded-lg border border-neutral-200 bg-white px-3 py-1.5 text-xs font-medium text-black hover:bg-neutral-100"
          >
            {copied ? <Check className="h-3.5 w-3.5" /> : <Copy className="h-3.5 w-3.5" />}
            <span>{copied ? "Copied!" : "Copy Summary"}</span>
          </button>

          <button
            type="button"
            onClick={() => setExportOpen((v) => !v)}
            aria-expanded={exportOpen}
            className="press inline-flex items-center gap-1.5 rounded-lg bg-black px-3.5 py-1.5 text-xs font-medium text-white hover:bg-neutral-800"
          >
            <Download className="h-3.5 w-3.5" /> Export
          </button>

          {exportOpen && (
            <div className="animate-pop-in absolute right-0 top-10 z-50 w-60 rounded-xl border border-neutral-200 bg-white p-1.5 text-xs shadow-xl">
              <a
                href={api.exportDashboardUrl(data.dataset_id, "html")}
                onClick={() => setExportOpen(false)}
                className="flex w-full items-center gap-2.5 rounded-lg px-3 py-2 text-left text-neutral-800 hover:bg-neutral-100"
              >
                <FileCode2 className="h-3.5 w-3.5 shrink-0" />
                <div>
                  <div className="font-medium text-black">Interactive HTML</div>
                  <div className="text-[10px] text-neutral-500">Share via browser, email, or Teams</div>
                </div>
              </a>
              <button
                type="button"
                onClick={() => {
                  setExportOpen(false);
                  window.print();
                }}
                className="flex w-full items-center gap-2.5 rounded-lg px-3 py-2 text-left text-neutral-800 hover:bg-neutral-100"
              >
                <Printer className="h-3.5 w-3.5 shrink-0" />
                <div>
                  <div className="font-medium text-black">Print / Save PDF</div>
                  <div className="text-[10px] text-neutral-500">Presentation-ready PDF handout</div>
                </div>
              </button>
              <a
                href={api.exportDashboardUrl(data.dataset_id, "csv")}
                onClick={() => setExportOpen(false)}
                className="flex w-full items-center gap-2.5 rounded-lg px-3 py-2 text-left text-neutral-800 hover:bg-neutral-100"
              >
                <FileSpreadsheet className="h-3.5 w-3.5 shrink-0" />
                <div>
                  <div className="font-medium text-black">CSV for Excel / BI</div>
                  <div className="text-[10px] text-neutral-500">Import into Power BI, Tableau, Sheets</div>
                </div>
              </a>
              <a
                href={api.exportDashboardUrl(data.dataset_id, "json")}
                onClick={() => setExportOpen(false)}
                className="flex w-full items-center gap-2.5 rounded-lg px-3 py-2 text-left text-neutral-800 hover:bg-neutral-100"
              >
                <FileText className="h-3.5 w-3.5 shrink-0" />
                <div>
                  <div className="font-medium text-black">Dashboard JSON Spec</div>
                  <div className="text-[10px] text-neutral-500">Structured KPIs & chart specs</div>
                </div>
              </a>
            </div>
          )}
        </div>
      </div>

      {/* Interactive Chart & Component Selector */}
      <section className="flex flex-wrap items-center gap-2 rounded-xl border border-neutral-200 bg-neutral-50 px-4 py-2.5 text-xs print:hidden">
        <span className="mr-1 font-medium text-neutral-600">Components:</span>
        <button
          type="button"
          onClick={() => {
            setSelectedTypes([]);
            setShowKpis(true);
            setShowTakeaways(true);
            setShowSummaryTable(true);
          }}
          className={`press rounded-full border px-3 py-1 text-[11px] font-medium ${
            selectedTypes.length === 0 && showKpis && showTakeaways && showSummaryTable
              ? "border-black bg-black text-white"
              : "border-neutral-300 bg-white text-neutral-700 hover:border-black"
          }`}
        >
          Auto
        </button>
        {availableTypes.map((t) => {
          const active = selectedTypes.includes(t);
          return (
            <button
              key={t}
              type="button"
              onClick={() => toggleChartType(t)}
              className={`press rounded-full border px-3 py-1 text-[11px] font-medium capitalize ${
                active
                  ? "border-black bg-black text-white"
                  : "border-neutral-300 bg-white text-neutral-700 hover:border-black"
              }`}
            >
              {t} chart
            </button>
          );
        })}
        <span className="mx-1 h-4 w-px bg-neutral-300" />
        <button
          type="button"
          onClick={() => setShowKpis((v) => !v)}
          className={`press rounded-full border px-2.5 py-1 text-[11px] ${
            showKpis ? "border-black bg-black text-white" : "border-neutral-300 bg-white text-neutral-600"
          }`}
        >
          KPIs
        </button>
        <button
          type="button"
          onClick={() => setShowTakeaways((v) => !v)}
          className={`press rounded-full border px-2.5 py-1 text-[11px] ${
            showTakeaways ? "border-black bg-black text-white" : "border-neutral-300 bg-white text-neutral-600"
          }`}
        >
          Takeaways
        </button>
        <button
          type="button"
          onClick={() => setShowSummaryTable((v) => !v)}
          className={`press rounded-full border px-2.5 py-1 text-[11px] ${
            showSummaryTable ? "border-black bg-black text-white" : "border-neutral-300 bg-white text-neutral-600"
          }`}
        >
          Summary Table
        </button>
      </section>

      {/* KPI Cards */}
      {showKpis && (
        <section className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
          {data.kpis.map((k) => (
            <div key={k.label} className="rounded-xl border border-neutral-200 bg-white p-4">
              <div className="truncate text-[10px] font-medium uppercase tracking-wider text-neutral-500">{k.label}</div>
              <div className="mt-1 truncate text-xl font-semibold tabular-nums text-black">{k.value}</div>
              <div className="mt-0.5 truncate text-[11px] text-neutral-500">{k.sub}</div>
            </div>
          ))}
        </section>
      )}

      {/* Key Takeaways */}
      {showTakeaways && data.takeaways.length > 0 && (
        <section className="rounded-xl border border-neutral-200 bg-neutral-50 p-5">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-neutral-500">Key Takeaways</h3>
          <ul className="mt-2.5 space-y-1.5 text-sm text-neutral-800">
            {data.takeaways.map((t, i) => (
              <li key={i} className="flex gap-2">
                <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-black" />
                <span>{t}</span>
              </li>
            ))}
          </ul>
        </section>
      )}

      {/* Custom Visualization Studio (25+ interactive chart types) */}
      <VisualizationStudio
        datasetId={data.dataset_id}
        columns={data.column_summary.map((c) => ({
          name: c.name,
          type: c.type,
          distinct_count: c.distinct_count,
        }))}
      />

      {/* Charts Grid */}
      {visibleCharts.length > 0 && (
        <section className="grid gap-4 lg:grid-cols-2">
          {visibleCharts.map((chart, idx) => (
            <div key={`${chart.type}-${idx}`} className="rounded-xl border border-neutral-200 bg-white p-4">
              {chart.subtitle && <div className="mb-1 text-[11px] text-neutral-500">{chart.subtitle}</div>}
              <EChartView spec={chart} />
            </div>
          ))}
        </section>
      )}

      {/* Column Summary Table */}
      {showSummaryTable && (
      <section className="overflow-hidden rounded-xl border border-neutral-200 bg-white">
        <div className="border-b border-neutral-200 px-5 py-3">
          <h3 className="text-sm font-semibold text-black">Column Summary</h3>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-neutral-200 bg-neutral-50 text-[11px] uppercase tracking-wider text-neutral-500">
              <tr>
                <th className="px-4 py-2.5 font-medium">Column</th>
                <th className="px-4 py-2.5 font-medium">Type</th>
                <th className="px-4 py-2.5 font-medium">Distinct</th>
                <th className="px-4 py-2.5 font-medium">Missing</th>
                <th className="px-4 py-2.5 font-medium">Min</th>
                <th className="px-4 py-2.5 font-medium">Max</th>
                <th className="px-4 py-2.5 font-medium">Mean</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-neutral-100">
              {data.column_summary.map((col) => (
                <tr key={col.name}>
                  <td className="px-4 py-2.5 font-medium text-black">{col.name}</td>
                  <td className="px-4 py-2.5 font-mono text-[11px] text-neutral-500">{col.type}</td>
                  <td className="px-4 py-2.5 tabular-nums text-neutral-700">{col.distinct_count.toLocaleString()}</td>
                  <td className="px-4 py-2.5 tabular-nums text-neutral-700">{col.null_percent}%</td>
                  <td className="px-4 py-2.5 tabular-nums text-neutral-700">{col.min ?? "—"}</td>
                  <td className="px-4 py-2.5 tabular-nums text-neutral-700">{col.max ?? "—"}</td>
                  <td className="px-4 py-2.5 tabular-nums text-neutral-700">{col.mean ?? "—"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
      )}
    </div>
  );
}
