"use client";

import { useMemo, useState } from "react";
import { Plus, Sparkles } from "lucide-react";
import { api } from "@/lib/api";
import { CHART_CATALOGUE, classifyColumnType, recommendChartTypes } from "@/lib/vizEngine";
import type { ChartSpec } from "@/types";
import EChartView from "./EChartView";

interface ColMeta {
  name: string;
  type: string;
  distinct_count: number;
}

interface Props {
  datasetId: string;
  columns: ColMeta[];
}

function qIdent(name: string): string {
  return `"${name.replace(/"/g, '""')}"`;
}

export default function VisualizationStudio({ datasetId, columns }: Props) {
  const numericCols = useMemo(() => columns.filter((c) => classifyColumnType(c.type, c.name) === "numeric"), [columns]);
  const [xCol, setXCol] = useState(columns[0]?.name || "");
  const [groupCol, setGroupCol] = useState("");
  const [yCol, setYCol] = useState(numericCols[0]?.name || "__count__");
  const [agg, setAgg] = useState<"SUM" | "AVG" | "COUNT" | "MIN" | "MAX">("SUM");
  const [chartType, setChartType] = useState<ChartSpec["type"]>("bar");
  const [limit, setLimit] = useState(12);
  const [chartSpec, setChartSpec] = useState<ChartSpec | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  const xMeta = columns.find((c) => c.name === xCol);
  const yMeta = columns.find((c) => c.name === yCol);
  const xKind = xMeta ? classifyColumnType(xMeta.type, xMeta.name) : "categorical";
  const yKind = yCol === "__count__" ? "count" : yMeta ? classifyColumnType(yMeta.type, yMeta.name) : "categorical";
  const recommended = useMemo(() => recommendChartTypes(xKind, yKind), [xKind, yKind]);

  async function buildChart() {
    if (!xCol) return;
    setBusy(true);
    setError("");
    try {
      const qx = qIdent(xCol);
      let sql = "";
      let specType = chartType;
      let specX = "x_val";
      let specY = "y_val";
      let title = "";

      if (chartType === "correlation_matrix") {
        const eda = await api.runEda(datasetId);
        if (!eda.correlations.length) {
          setError("At least 2 numeric columns with variance are needed for a Correlation Matrix.");
          setChartSpec(null);
        } else {
          setChartSpec({
            type: "correlation_matrix",
            title: "Pearson Correlation Matrix",
            x: "col_a",
            y: "r",
            data: eda.correlations as unknown as Record<string, unknown>[],
          });
        }
        setBusy(false);
        return;
      }

      const needsGroup =
        chartType === "sankey" ||
        chartType === "grouped_bar" ||
        chartType === "stacked_bar" ||
        chartType === "stacked_bar_100";

      if (needsGroup) {
        if (!groupCol || groupCol === xCol) {
          setError("Select a different 'Group / Target' column for Grouped, Stacked, or Sankey charts.");
          setBusy(false);
          return;
        }
        const qg = qIdent(groupCol);
        const metricExpr =
          yCol === "__count__" || agg === "COUNT" ? "COUNT(*)" : `ROUND(${agg}(${qIdent(yCol)}), 2)`;
        sql = `SELECT COALESCE(CAST(${qx} AS VARCHAR), 'Unknown') AS x_val, COALESCE(CAST(${qg} AS VARCHAR), 'Unknown') AS grp_val, ${metricExpr} AS y_val FROM data GROUP BY 1, 2 ORDER BY 3 DESC LIMIT ${Math.min(limit * 4, 80)}`;
        const res = await api.runSql(datasetId, sql);
        if (!res.rows.length) {
          setError("Query returned no rows for the selected columns.");
          setChartSpec(null);
        } else {
          setChartSpec({
            type: chartType,
            title: chartType === "sankey" ? `${xCol} → ${groupCol}` : `${agg} of ${yCol === "__count__" ? "Rows" : yCol} by ${xCol} & ${groupCol}`,
            x: "x_val",
            y: "y_val",
            groupBy: "grp_val",
            data: res.rows,
          });
        }
        setBusy(false);
        return;
      }

      if (chartType === "scatter" || chartType === "bubble" || chartType === "parallel") {
        if (yCol === "__count__" || yKind !== "numeric") {
          setError("Select a numeric Y column for Scatter, Bubble, or Parallel Coordinates plots.");
          setBusy(false);
          return;
        }
        const qy = qIdent(yCol);
        sql = `SELECT ${qx} AS x_val, ${qy} AS y_val FROM data WHERE ${qx} IS NOT NULL AND ${qy} IS NOT NULL LIMIT 150`;
        title = `${yCol} vs ${xCol}`;
        specX = "x_val";
        specY = "y_val";
      } else if (yCol === "__count__" || agg === "COUNT") {
        sql = `SELECT COALESCE(CAST(${qx} AS VARCHAR), 'Unknown') AS x_val, COUNT(*) AS y_val FROM data GROUP BY 1 ORDER BY 2 DESC LIMIT ${limit}`;
        title = `Count by ${xCol}`;
      } else {
        const qy = qIdent(yCol);
        sql = `SELECT COALESCE(CAST(${qx} AS VARCHAR), 'Unknown') AS x_val, ROUND(${agg}(${qy}), 2) AS y_val FROM data GROUP BY 1 ORDER BY 2 DESC LIMIT ${limit}`;
        title = `${agg} of ${yCol} by ${xCol}`;
      }

      const res = await api.runSql(datasetId, sql);
      if (!res.rows.length) {
        setError("Query returned no rows for the selected columns.");
        setChartSpec(null);
      } else {
        setChartSpec({ type: specType, title, x: specX, y: specY, data: res.rows });
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not generate chart.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <section className="space-y-4 rounded-xl border border-neutral-200 bg-white p-5 print:hidden">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h3 className="text-sm font-semibold text-black">Custom Visualization Studio</h3>
          <p className="text-[11px] text-neutral-500">
            Select any columns to generate live DuckDB-backed visualizations ({CHART_CATALOGUE.length} interactive types).
          </p>
        </div>
      </div>

      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-6">
        <label className="space-y-1 text-xs">
          <span className="font-medium text-neutral-600">X Axis / Source</span>
          <select
            value={xCol}
            onChange={(e) => setXCol(e.target.value)}
            className="w-full rounded-lg border border-neutral-200 bg-white px-2.5 py-1.5 text-xs text-black outline-none focus:border-black"
          >
            {columns.map((c) => (
              <option key={c.name} value={c.name}>
                {c.name} ({c.type})
              </option>
            ))}
          </select>
        </label>

        <label className="space-y-1 text-xs">
          <span className="font-medium text-neutral-600">Group / Target</span>
          <select
            value={groupCol}
            onChange={(e) => setGroupCol(e.target.value)}
            className="w-full rounded-lg border border-neutral-200 bg-white px-2.5 py-1.5 text-xs text-black outline-none focus:border-black"
          >
            <option value="">None (single series)</option>
            {columns.map((c) => (
              <option key={c.name} value={c.name}>
                {c.name}
              </option>
            ))}
          </select>
        </label>

        <label className="space-y-1 text-xs">
          <span className="font-medium text-neutral-600">Y Axis / Metric</span>
          <select
            value={yCol}
            onChange={(e) => setYCol(e.target.value)}
            className="w-full rounded-lg border border-neutral-200 bg-white px-2.5 py-1.5 text-xs text-black outline-none focus:border-black"
          >
            <option value="__count__">Row Count (*)</option>
            {numericCols.map((c) => (
              <option key={c.name} value={c.name}>
                {c.name}
              </option>
            ))}
          </select>
        </label>

        <label className="space-y-1 text-xs">
          <span className="font-medium text-neutral-600">Aggregation</span>
          <select
            value={agg}
            onChange={(e) => setAgg(e.target.value as typeof agg)}
            disabled={yCol === "__count__"}
            className="w-full rounded-lg border border-neutral-200 bg-white px-2.5 py-1.5 text-xs text-black outline-none focus:border-black disabled:opacity-50"
          >
            <option value="SUM">SUM</option>
            <option value="AVG">AVG</option>
            <option value="COUNT">COUNT</option>
            <option value="MIN">MIN</option>
            <option value="MAX">MAX</option>
          </select>
        </label>

        <label className="space-y-1 text-xs">
          <span className="font-medium text-neutral-600">Chart Type</span>
          <select
            value={chartType}
            onChange={(e) => setChartType(e.target.value as ChartSpec["type"])}
            className="w-full rounded-lg border border-neutral-200 bg-white px-2.5 py-1.5 text-xs text-black outline-none focus:border-black"
          >
            {CHART_CATALOGUE.map((def) => (
              <option key={def.id} value={def.id}>
                {def.label}
              </option>
            ))}
          </select>
        </label>

        <div className="flex items-end gap-2">
          <label className="w-16 space-y-1 text-xs">
            <span className="font-medium text-neutral-600">Top N</span>
            <input
              type="number"
              min={2}
              max={100}
              value={limit}
              onChange={(e) => setLimit(Math.max(2, Math.min(100, Number(e.target.value) || 12)))}
              className="w-full rounded-lg border border-neutral-200 bg-white px-2 py-1.5 text-xs text-black outline-none focus:border-black"
            />
          </label>
          <button
            type="button"
            disabled={busy || !xCol}
            onClick={buildChart}
            className="press inline-flex flex-1 items-center justify-center gap-1.5 rounded-lg bg-black px-3 py-1.5 text-xs font-medium text-white hover:bg-neutral-800 disabled:opacity-40"
          >
            <Plus className="h-3.5 w-3.5" /> {busy ? "Running..." : "Generate"}
          </button>
        </div>
      </div>

      {/* Intelligent Chart Recommendations */}
      <div className="flex flex-wrap items-center gap-1.5 text-[11px]">
        <span className="inline-flex items-center gap-1 font-medium text-neutral-500">
          <Sparkles className="h-3 w-3" /> Recommended:
        </span>
        {recommended.slice(0, 6).map((id) => {
          const def = CHART_CATALOGUE.find((c) => c.id === id);
          if (!def) return null;
          return (
            <button
              key={id}
              type="button"
              onClick={() => setChartType(id)}
              className={`press rounded-full border px-2.5 py-0.5 font-medium ${
                chartType === id
                  ? "border-black bg-black text-white"
                  : "border-neutral-200 bg-neutral-50 text-neutral-700 hover:border-black"
              }`}
            >
              {def.label}
            </button>
          );
        })}
      </div>

      {error && <p className="rounded-lg border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-700">{error}</p>}

      {chartSpec && <EChartView spec={chartSpec} />}
    </section>
  );
}
