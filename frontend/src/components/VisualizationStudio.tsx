"use client";

import { useMemo, useState } from "react";
import { GripVertical, Maximize2, Minimize2, Plus, Sparkles, Trash2 } from "lucide-react";
import { api } from "@/lib/api";
import { CHART_CATALOGUE, classifyColumnType, recommendChartTypes } from "@/lib/vizEngine";
import type { ChartSpec } from "@/types";
import EChartView from "./EChartView";

interface ColMeta {
  name: string;
  type: string;
  distinct_count: number;
}

interface DashboardWidget {
  id: string;
  spec: ChartSpec;
  fullWidth: boolean;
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
  const [selectedChartTypes, setSelectedChartTypes] = useState<ChartSpec["type"][]>(["bar"]);
  const [limit, setLimit] = useState(12);
  const [widgets, setWidgets] = useState<DashboardWidget[]>([]);
  const [dragIdx, setDragIdx] = useState<number | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  const xMeta = columns.find((c) => c.name === xCol);
  const yMeta = columns.find((c) => c.name === yCol);
  const xKind = xMeta ? classifyColumnType(xMeta.type, xMeta.name) : "categorical";
  const yKind = yCol === "__count__" ? "count" : yMeta ? classifyColumnType(yMeta.type, yMeta.name) : "categorical";
  const recommended = useMemo(() => recommendChartTypes(xKind, yKind), [xKind, yKind]);

  function toggleType(id: ChartSpec["type"]) {
    setSelectedChartTypes((prev) =>
      prev.includes(id) ? (prev.length > 1 ? prev.filter((t) => t !== id) : prev) : [...prev, id]
    );
  }

  async function addCharts() {
    if (!xCol || selectedChartTypes.length === 0) return;
    setBusy(true);
    setError("");
    try {
      const qx = qIdent(xCol);
      const added: DashboardWidget[] = [];

      for (const chartType of selectedChartTypes) {
        if (chartType === "correlation_matrix") {
          const eda = await api.runEda(datasetId);
          if (eda.correlations.length > 0) {
            added.push({
              id: `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
              fullWidth: true,
              spec: {
                type: "correlation_matrix",
                title: "Pearson Correlation Matrix",
                x: "col_a",
                y: "r",
                data: eda.correlations as unknown as Record<string, unknown>[],
              },
            });
          } else {
            setError("At least 2 numeric columns are required for a Correlation Matrix.");
          }
          continue;
        }

        const needsGroup =
          chartType === "sankey" ||
          chartType === "grouped_bar" ||
          chartType === "stacked_bar" ||
          chartType === "stacked_bar_100";

        if (needsGroup) {
          if (!groupCol || groupCol === xCol) {
            setError("Choose a different 'Group / Target' column for Grouped, Stacked, or Sankey charts.");
            continue;
          }
          const qg = qIdent(groupCol);
          const metricExpr =
            yCol === "__count__" || agg === "COUNT" ? "COUNT(*)" : `ROUND(${agg}(${qIdent(yCol)}), 2)`;
          const sql = `SELECT COALESCE(CAST(${qx} AS VARCHAR), 'Unknown') AS x_val, COALESCE(CAST(${qg} AS VARCHAR), 'Unknown') AS grp_val, ${metricExpr} AS y_val FROM data GROUP BY 1, 2 ORDER BY 3 DESC LIMIT ${Math.min(limit * 4, 80)}`;
          const res = await api.runSql(datasetId, sql);
          if (res.rows.length > 0) {
            added.push({
              id: `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
              fullWidth: chartType === "sankey",
              spec: {
                type: chartType,
                title: chartType === "sankey" ? `${xCol} → ${groupCol}` : `${agg} of ${yCol === "__count__" ? "Rows" : yCol} by ${xCol} & ${groupCol}`,
                x: "x_val",
                y: "y_val",
                groupBy: "grp_val",
                data: res.rows,
              },
            });
          }
          continue;
        }

        if (chartType === "scatter" || chartType === "bubble" || chartType === "parallel") {
          if (yCol === "__count__" || yKind !== "numeric") {
            setError("Select a numeric Y column for Scatter, Bubble, or Parallel Coordinates plots.");
            continue;
          }
          const qy = qIdent(yCol);
          const sql = `SELECT ${qx} AS x_val, ${qy} AS y_val FROM data WHERE ${qx} IS NOT NULL AND ${qy} IS NOT NULL LIMIT 150`;
          const res = await api.runSql(datasetId, sql);
          if (res.rows.length > 0) {
            added.push({
              id: `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
              fullWidth: false,
              spec: { type: chartType, title: `${yCol} vs ${xCol}`, x: "x_val", y: "y_val", data: res.rows },
            });
          }
          continue;
        }

        const sql =
          yCol === "__count__" || agg === "COUNT"
            ? `SELECT COALESCE(CAST(${qx} AS VARCHAR), 'Unknown') AS x_val, COUNT(*) AS y_val FROM data GROUP BY 1 ORDER BY 2 DESC LIMIT ${limit}`
            : `SELECT COALESCE(CAST(${qx} AS VARCHAR), 'Unknown') AS x_val, ROUND(${agg}(${qIdent(yCol)}), 2) AS y_val FROM data GROUP BY 1 ORDER BY 2 DESC LIMIT ${limit}`;
        const title =
          yCol === "__count__" || agg === "COUNT"
            ? `Count by ${xCol}`
            : `${agg} of ${yCol} by ${xCol}`;
        const res = await api.runSql(datasetId, sql);
        if (res.rows.length > 0) {
          added.push({
            id: `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
            fullWidth: false,
            spec: { type: chartType, title, x: "x_val", y: "y_val", data: res.rows },
          });
        }
      }

      if (added.length > 0) setWidgets((prev) => [...prev, ...added]);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not generate selected charts.");
    } finally {
      setBusy(false);
    }
  }

  function moveWidget(fromIdx: number, toIdx: number) {
    if (fromIdx === toIdx) return;
    setWidgets((prev) => {
      const copy = [...prev];
      const [item] = copy.splice(fromIdx, 1);
      copy.splice(toIdx, 0, item);
      return copy;
    });
  }

  return (
    <section className="space-y-4 rounded-xl border border-neutral-200 bg-white p-5 print:hidden">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h3 className="text-sm font-semibold text-black">Custom Dashboard Builder (Multi-Chart & Drag-and-Drop)</h3>
          <p className="text-[11px] text-neutral-500">
            Select multiple chart types at once, add them to your canvas, resize Half/Full width, and drag cards to reorder.
          </p>
        </div>
        {widgets.length > 0 && (
          <button
            type="button"
            onClick={() => setWidgets([])}
            className="press rounded-lg border border-red-200 px-2.5 py-1 text-[11px] font-medium text-red-600 hover:bg-red-50"
          >
            Clear canvas ({widgets.length})
          </button>
        )}
      </div>

      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-5">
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
            disabled={busy || !xCol || selectedChartTypes.length === 0}
            onClick={addCharts}
            className="press inline-flex flex-1 items-center justify-center gap-1.5 rounded-lg bg-black px-3 py-1.5 text-xs font-medium text-white hover:bg-neutral-800 disabled:opacity-40"
          >
            <Plus className="h-3.5 w-3.5" />
            {busy ? "Adding..." : `Add (${selectedChartTypes.length})`}
          </button>
        </div>
      </div>

      {/* Multi-select chart chips */}
      <div className="space-y-2">
        <div className="flex flex-wrap items-center gap-1.5 text-[11px]">
          <span className="inline-flex items-center gap-1 font-medium text-neutral-500">
            <Sparkles className="h-3 w-3" /> Select charts to add:
          </span>
          {recommended.slice(0, 6).map((id) => {
            const def = CHART_CATALOGUE.find((c) => c.id === id);
            if (!def) return null;
            const active = selectedChartTypes.includes(id);
            return (
              <button
                key={id}
                type="button"
                onClick={() => toggleType(id)}
                className={`press rounded-full border px-2.5 py-0.5 font-medium ${
                  active
                    ? "border-black bg-black text-white"
                    : "border-neutral-200 bg-neutral-50 text-neutral-700 hover:border-black"
                }`}
              >
                {def.label}
              </button>
            );
          })}
        </div>

        <details className="text-[11px]">
          <summary className="cursor-pointer font-medium text-neutral-500 hover:text-black">
            Show all {CHART_CATALOGUE.length} chart types
          </summary>
          <div className="mt-2 flex flex-wrap gap-1.5">
            {CHART_CATALOGUE.map((def) => {
              const active = selectedChartTypes.includes(def.id);
              return (
                <button
                  key={def.id}
                  type="button"
                  onClick={() => toggleType(def.id)}
                  className={`press rounded-full border px-2.5 py-0.5 ${
                    active
                      ? "border-black bg-black font-medium text-white"
                      : "border-neutral-200 bg-white text-neutral-700 hover:border-black"
                  }`}
                >
                  {def.label}
                </button>
              );
            })}
          </div>
        </details>
      </div>

      {error && <p className="rounded-lg border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-700">{error}</p>}

      {/* Drag-and-Drop Multi-Chart Canvas */}
      {widgets.length > 0 && (
        <div className="grid gap-4 pt-2 lg:grid-cols-2">
          {widgets.map((w, idx) => (
            <div
              key={w.id}
              draggable
              onDragStart={() => setDragIdx(idx)}
              onDragOver={(e) => e.preventDefault()}
              onDrop={() => {
                if (dragIdx !== null) moveWidget(dragIdx, idx);
                setDragIdx(null);
              }}
              className={`rounded-xl border border-neutral-200 bg-neutral-50/50 p-2 transition ${
                w.fullWidth ? "lg:col-span-2" : "lg:col-span-1"
              } ${dragIdx === idx ? "opacity-50" : "opacity-100"}`}
            >
              <div className="mb-1.5 flex items-center justify-between px-1 text-[11px] text-neutral-500">
                <span className="inline-flex cursor-grab items-center gap-1 font-medium active:cursor-grabbing">
                  <GripVertical className="h-3.5 w-3.5" /> Drag to reorder
                </span>
                <div className="flex items-center gap-1">
                  <button
                    type="button"
                    onClick={() =>
                      setWidgets((prev) =>
                        prev.map((x) => (x.id === w.id ? { ...x, fullWidth: !x.fullWidth } : x))
                      )
                    }
                    className="press inline-flex items-center gap-1 rounded px-1.5 py-0.5 hover:bg-neutral-200 hover:text-black"
                    title={w.fullWidth ? "Set half width" : "Set full width"}
                  >
                    {w.fullWidth ? <Minimize2 className="h-3 w-3" /> : <Maximize2 className="h-3 w-3" />}
                    <span>{w.fullWidth ? "Half" : "Full"}</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => setWidgets((prev) => prev.filter((x) => x.id !== w.id))}
                    className="press rounded p-1 text-red-500 hover:bg-red-50 hover:text-red-600"
                    title="Remove chart"
                    aria-label="Remove chart"
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </button>
                </div>
              </div>
              <EChartView spec={w.spec} />
            </div>
          ))}
        </div>
      )}
    </section>
  );
}
