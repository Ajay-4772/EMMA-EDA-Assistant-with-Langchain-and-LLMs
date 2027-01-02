"use client";

import { useEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import * as echarts from "echarts";
import { ChevronDown, Download, Maximize2, Minimize2 } from "lucide-react";
import { CHART_CATALOGUE, CHART_PALETTE, getCompatibleChartTypes, type VizCategory } from "@/lib/vizEngine";
import type { ChartSpec } from "@/types";

function shortLabel(val: unknown): string {
  const s = String(val ?? "");
  return s.length > 18 ? s.slice(0, 16) + "…" : s;
}

function quantile(sorted: number[], p: number): number {
  if (!sorted.length) return 0;
  const idx = (sorted.length - 1) * p;
  const lo = Math.floor(idx);
  const hi = Math.ceil(idx);
  if (lo === hi) return sorted[lo];
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (idx - lo);
}

const SINGLE_SERIES_PALETTE = [
  "#2563EB", // royal blue
  "#D4A373", // warm sandal
  "#E11D48", // rose red
  "#7C3AED", // violet
  "#059669", // emerald
  "#0891B2", // cyan teal
  "#D97706", // amber
  "#4F46E5", // indigo
  "#0D9488", // teal
  "#C026D3", // magenta
];

function pickSeriesColor(seed: string): string {
  let h = 0;
  for (let i = 0; i < seed.length; i++) h = (h * 31 + seed.charCodeAt(i)) >>> 0;
  return SINGLE_SERIES_PALETTE[h % SINGLE_SERIES_PALETTE.length];
}

function buildOption(spec: ChartSpec, activeType: ChartSpec["type"], isDark: boolean): echarts.EChartsOption {
  const fg = isDark ? "#ffffff" : "#0a0a0a";
  const muted = isDark ? "#a3a3a3" : "#525252";
  const split = isDark ? "#262626" : "#f0f0f0";
  const tooltipBg = isDark ? "#171717" : "#ffffff";
  const tooltipBorder = isDark ? "#333333" : "#e5e5e5";

  const categories = spec.data.map((d) => shortLabel(d[spec.x]));
  const values = spec.data.map((d) => {
    const raw = d[spec.y];
    return typeof raw === "number" ? raw : Number(raw) || 0;
  });
  const kvData = spec.data.map((d, i) => ({
    name: shortLabel(d[spec.x]),
    value: Number(d[spec.y]) || 0,
    itemStyle: { color: CHART_PALETTE[i % CHART_PALETTE.length] },
  }));

  const PRIMARY = pickSeriesColor(`${spec.title}|${spec.x}|${spec.y}|${activeType}`);
  const HIST_COLOR = pickSeriesColor(`hist|${spec.title}|${spec.x}`);
  const CUMULATIVE_COLOR = "#059669";
  const NEGATIVE_COLOR = "#EF4444";
  const TOTAL_COLOR = isDark ? "#E5E7EB" : "#0F172A";

  const baseTitle = { text: spec.title, left: "center" as const, textStyle: { fontSize: 14, fontWeight: 600, color: fg } };
  const baseTooltip = { backgroundColor: tooltipBg, borderColor: tooltipBorder, textStyle: { color: fg } };

  if (activeType === "correlation_matrix") {
    const labels = Array.from(new Set(spec.data.flatMap((d) => [String(d.col_a ?? ""), String(d.col_b ?? "")]).filter(Boolean)));
    const idxMap = new Map(labels.map((l, i) => [l, i]));
    const matrix: [number, number, number][] = [];
    labels.forEach((_l, i) => matrix.push([i, i, 1]));
    spec.data.forEach((d) => {
      const a = idxMap.get(String(d.col_a ?? ""));
      const b = idxMap.get(String(d.col_b ?? ""));
      const r = Number(Number(d.r ?? d.pearson_r ?? 0).toFixed(2));
      if (a !== undefined && b !== undefined) {
        matrix.push([a, b, r], [b, a, r]);
      }
    });
    return {
      backgroundColor: "transparent",
      title: baseTitle,
      tooltip: { ...baseTooltip, position: "top", formatter: (p: any) => `${labels[p.value[0]]} × ${labels[p.value[1]]}: r = ${p.value[2]}` },
      grid: { left: 88, right: 24, top: 52, bottom: 88, containLabel: true },
      xAxis: { type: "category", data: labels, axisLabel: { rotate: 28, color: muted, fontSize: 10 } },
      yAxis: { type: "category", data: labels, axisLabel: { color: muted, fontSize: 10 } },
      visualMap: { min: -1, max: 1, calculable: true, orient: "horizontal", left: "center", bottom: 4, inRange: { color: ["#EF4444", "#F5F5F5", "#2563EB"] }, textStyle: { color: muted, fontSize: 10 } },
      series: [{ type: "heatmap", data: matrix, label: { show: labels.length <= 8, color: "#0a0a0a", fontSize: 10 } }],
    };
  }

  if (activeType === "sankey" && spec.groupBy) {
    const nodeNames = Array.from(new Set(spec.data.flatMap((d) => [shortLabel(d[spec.x]), shortLabel(d[spec.groupBy!])])));
    const links = spec.data
      .map((d) => ({
        source: shortLabel(d[spec.x]),
        target: shortLabel(d[spec.groupBy!]),
        value: Math.max(0.01, Number(d[spec.y]) || 0),
      }))
      .filter((l) => l.source !== l.target);
    return {
      backgroundColor: "transparent",
      color: CHART_PALETTE,
      title: baseTitle,
      tooltip: { ...baseTooltip, trigger: "item" },
      series: [
        {
          type: "sankey",
          top: 48,
          bottom: 20,
          left: 16,
          right: 120,
          emphasis: { focus: "adjacency" },
          lineStyle: { color: "gradient", curveness: 0.5, opacity: 0.5 },
          label: { color: fg, fontSize: 11 },
          data: nodeNames.map((name, i) => ({ name, itemStyle: { color: CHART_PALETTE[i % CHART_PALETTE.length] } })),
          links,
        },
      ],
    };
  }

  if ((activeType === "grouped_bar" || activeType === "stacked_bar" || activeType === "stacked_bar_100") && spec.groupBy) {
    const xCats = Array.from(new Set(spec.data.map((d) => shortLabel(d[spec.x]))));
    const gCats = Array.from(new Set(spec.data.map((d) => shortLabel(d[spec.groupBy!]))));
    const map = new Map<string, number>();
    spec.data.forEach((d) => {
      const k = `${shortLabel(d[spec.x])}|||${shortLabel(d[spec.groupBy!])}`;
      map.set(k, (map.get(k) || 0) + (Number(d[spec.y]) || 0));
    });
    const colTotals = xCats.map((xc) => gCats.reduce((sum, gc) => sum + (map.get(`${xc}|||${gc}`) || 0), 0) || 1);
    const isStacked = activeType !== "grouped_bar";
    const is100 = activeType === "stacked_bar_100";
    return {
      backgroundColor: "transparent",
      color: CHART_PALETTE,
      title: baseTitle,
      tooltip: { ...baseTooltip, trigger: "axis" },
      legend: { bottom: 0, type: "scroll", textStyle: { color: muted, fontSize: 11 } },
      grid: { left: 56, right: 24, top: 52, bottom: 72, containLabel: true },
      xAxis: { type: "category", data: xCats, axisLabel: { rotate: xCats.length > 6 ? 26 : 0, color: muted, fontSize: 11 } },
      yAxis: { type: "value", max: is100 ? 100 : undefined, axisLabel: { color: muted, formatter: is100 ? "{value}%" : "{value}" }, splitLine: { lineStyle: { color: split } } },
      series: gCats.map((gc, i) => ({
        name: gc,
        type: "bar" as const,
        stack: isStacked ? "grp" : undefined,
        itemStyle: { color: CHART_PALETTE[i % CHART_PALETTE.length], borderRadius: isStacked ? 0 : [5, 5, 0, 0] },
        data: xCats.map((xc, xi) => {
          const raw = map.get(`${xc}|||${gc}`) || 0;
          return is100 ? Number(((raw / colTotals[xi]) * 100).toFixed(1)) : Number(raw.toFixed(2));
        }),
      })),
    };
  }

  if (activeType === "moving_avg") {
    const win = 3;
    const ma = values.map((_v, i) => {
      const start = Math.max(0, i - win + 1);
      const slice = values.slice(start, i + 1);
      return Number((slice.reduce((a, b) => a + b, 0) / slice.length).toFixed(2));
    });
    const upper = values.map((_v, i) => {
      const start = Math.max(0, i - win + 1);
      const slice = values.slice(start, i + 1);
      const avg = slice.reduce((a, b) => a + b, 0) / slice.length;
      const sd = Math.sqrt(slice.reduce((a, b) => a + (b - avg) ** 2, 0) / slice.length);
      return Number((avg + sd).toFixed(2));
    });
    const lower = values.map((_v, i) => {
      const start = Math.max(0, i - win + 1);
      const slice = values.slice(start, i + 1);
      const avg = slice.reduce((a, b) => a + b, 0) / slice.length;
      const sd = Math.sqrt(slice.reduce((a, b) => a + (b - avg) ** 2, 0) / slice.length);
      return Number(Math.max(0, avg - sd).toFixed(2));
    });
    return {
      backgroundColor: "transparent",
      title: baseTitle,
      tooltip: { ...baseTooltip, trigger: "axis" },
      legend: { bottom: 0, textStyle: { color: muted, fontSize: 11 } },
      grid: { left: 56, right: 24, top: 52, bottom: 72, containLabel: true },
      xAxis: { type: "category", data: categories, axisLabel: { rotate: categories.length > 6 ? 26 : 0, color: muted, fontSize: 11 } },
      yAxis: { type: "value", axisLabel: { color: muted }, splitLine: { lineStyle: { color: split } } },
      series: [
        { name: spec.y, type: "line", data: values, lineStyle: { color: "#94A3B8", width: 1.5 }, itemStyle: { color: "#94A3B8" } },
        { name: "3-pt Moving Avg", type: "line", smooth: true, data: ma, lineStyle: { color: "#2563EB", width: 2.5 }, itemStyle: { color: "#2563EB" } },
        { name: "Upper Band", type: "line", smooth: true, symbol: "none", data: upper, lineStyle: { color: "#10B981", type: "dashed", width: 1.2 } },
        { name: "Lower Band", type: "line", smooth: true, symbol: "none", data: lower, lineStyle: { color: "#F59E0B", type: "dashed", width: 1.2 } },
      ],
    };
  }

  if (activeType === "density_kde") {
    const nums = values.filter((n) => Number.isFinite(n));
    const minN = Math.min(...nums);
    const maxN = Math.max(...nums);
    const range = maxN - minN || 1;
    const bw = range / 8;
    const steps = 28;
    const xs: string[] = [];
    const ys: number[] = [];
    for (let s = 0; s <= steps; s++) {
      const xVal = minN + (range * s) / steps;
      const density =
        nums.reduce((acc, v) => acc + Math.exp(-0.5 * ((xVal - v) / bw) ** 2), 0) /
        (nums.length * bw * Math.sqrt(2 * Math.PI));
      xs.push(xVal >= 1000 ? xVal.toFixed(0) : xVal.toFixed(2));
      ys.push(Number(density.toFixed(5)));
    }
    return {
      backgroundColor: "transparent",
      title: baseTitle,
      tooltip: { ...baseTooltip, trigger: "axis" },
      grid: { left: 56, right: 24, top: 52, bottom: 52, containLabel: true },
      xAxis: { type: "category", data: xs, axisLabel: { color: muted, fontSize: 10, interval: 4 } },
      yAxis: { type: "value", name: "Density", axisLabel: { color: muted, fontSize: 10 }, splitLine: { lineStyle: { color: split } } },
      series: [
        {
          type: "line",
          smooth: true,
          symbol: "none",
          data: ys,
          lineStyle: { color: "#8B5CF6", width: 2.5 },
          areaStyle: {
            color: new echarts.graphic.LinearGradient(0, 0, 0, 1, [
              { offset: 0, color: "rgba(139, 92, 246, 0.35)" },
              { offset: 1, color: "rgba(139, 92, 246, 0.03)" },
            ]),
          },
        },
      ],
    };
  }

  if (activeType === "pie" || activeType === "donut") {
    return {
      backgroundColor: "transparent",
      color: CHART_PALETTE,
      title: baseTitle,
      tooltip: { ...baseTooltip, trigger: "item", formatter: "{b}: {c} ({d}%)" },
      legend: { bottom: 0, type: "scroll", textStyle: { color: muted, fontSize: 11 } },
      series: [
        {
          type: "pie",
          radius: activeType === "donut" ? ["42%", "68%"] : "65%",
          center: ["50%", "48%"],
          itemStyle: { borderRadius: 6, borderColor: isDark ? "#171717" : "#ffffff", borderWidth: 2 },
          label: { color: muted, fontSize: 11 },
          data: kvData,
        },
      ],
    };
  }

  if (activeType === "sunburst") {
    return {
      backgroundColor: "transparent",
      color: CHART_PALETTE,
      title: baseTitle,
      tooltip: { ...baseTooltip, trigger: "item" },
      series: [
        {
          type: "sunburst",
          radius: [16, "76%"],
          center: ["50%", "54%"],
          itemStyle: { borderRadius: 5, borderColor: isDark ? "#171717" : "#ffffff", borderWidth: 2 },
          label: { color: "#ffffff", fontSize: 10 },
          data: kvData.map((d) => ({ ...d, children: [] })),
        },
      ],
    };
  }

  if (activeType === "funnel") {
    return {
      backgroundColor: "transparent",
      color: CHART_PALETTE,
      title: baseTitle,
      tooltip: { ...baseTooltip, trigger: "item", formatter: "{b}: {c}" },
      series: [
        {
          type: "funnel",
          left: "10%",
          width: "80%",
          top: 52,
          bottom: 24,
          sort: "descending",
          gap: 3,
          label: { color: fg, fontSize: 11 },
          data: kvData,
        },
      ],
    };
  }

  if (activeType === "treemap") {
    return {
      backgroundColor: "transparent",
      color: CHART_PALETTE,
      title: baseTitle,
      tooltip: { ...baseTooltip, trigger: "item" },
      series: [
        {
          type: "treemap",
          top: 48,
          bottom: 16,
          roam: false,
          breadcrumb: { show: false },
          label: { show: true, color: "#ffffff", fontSize: 11 },
          itemStyle: { borderColor: isDark ? "#171717" : "#ffffff", borderWidth: 2, gapWidth: 2 },
          data: kvData,
        },
      ],
    };
  }

  if (activeType === "radar") {
    const maxVal = Math.max(...values, 1) * 1.15;
    return {
      backgroundColor: "transparent",
      color: CHART_PALETTE,
      title: baseTitle,
      tooltip: { ...baseTooltip, trigger: "item" },
      radar: {
        center: ["50%", "54%"],
        radius: "62%",
        indicator: categories.map((name) => ({ name, max: maxVal })),
        axisName: { color: muted, fontSize: 11 },
        splitLine: { lineStyle: { color: split } },
        splitArea: { areaStyle: { color: ["transparent"] } },
      },
      series: [
        {
          type: "radar",
          data: [
            {
              value: values,
              name: spec.y,
              lineStyle: { color: "#2563EB", width: 2 },
              itemStyle: { color: "#2563EB" },
              areaStyle: { color: "rgba(37, 99, 235, 0.25)" },
            },
          ],
        },
      ],
    };
  }

  if (activeType === "polar_bar") {
    return {
      backgroundColor: "transparent",
      color: CHART_PALETTE,
      title: baseTitle,
      tooltip: { ...baseTooltip, trigger: "item" },
      polar: { radius: [24, "72%"], center: ["50%", "54%"] },
      angleAxis: { max: Math.max(...values, 1) * 1.1, axisLabel: { color: muted, fontSize: 10 }, splitLine: { lineStyle: { color: split } } },
      radiusAxis: { type: "category", data: categories, axisLabel: { color: muted, fontSize: 10 } },
      series: [
        {
          type: "bar",
          coordinateSystem: "polar",
          data: values,
          itemStyle: { color: PRIMARY, borderRadius: 4 },
        },
      ],
    };
  }

  if (activeType === "gauge") {
    const total = values.reduce((a, b) => a + b, 0);
    const maxVal = Math.max(total, 1);
    const topVal = values[0] ?? 0;
    const pct = Number(((topVal / maxVal) * 100).toFixed(1));
    return {
      backgroundColor: "transparent",
      title: baseTitle,
      tooltip: { ...baseTooltip, formatter: `${categories[0] || spec.y}: ${topVal.toLocaleString()} (${pct}%)` },
      series: [
        {
          type: "gauge",
          center: ["50%", "60%"],
          radius: "78%",
          progress: { show: true, width: 16, itemStyle: { color: PRIMARY } },
          axisLine: { lineStyle: { width: 16, color: [[1, split]] } },
          axisTick: { show: false },
          splitLine: { length: 10, lineStyle: { color: muted } },
          axisLabel: { color: muted, distance: 20, fontSize: 10 },
          detail: { valueAnimation: true, fontSize: 22, color: fg, formatter: "{value}%" },
          data: [{ value: pct, name: `Top: ${categories[0] || ""}` }],
          title: { color: muted, fontSize: 12, offsetCenter: [0, "65%"] },
        },
      ],
    };
  }

  if (activeType === "horizontal_bar" || activeType === "dot_plot") {
    const isDot = activeType === "dot_plot";
    return {
      backgroundColor: "transparent",
      color: CHART_PALETTE,
      title: baseTitle,
      tooltip: { ...baseTooltip, trigger: "axis" },
      grid: { left: 110, right: 28, top: 50, bottom: 32, containLabel: true },
      xAxis: { type: "value", axisLabel: { color: muted, fontSize: 11 }, splitLine: { lineStyle: { color: split } } },
      yAxis: {
        type: "category",
        inverse: true,
        data: categories,
        axisLabel: { color: muted, fontSize: 11 },
        axisLine: { lineStyle: { color: split } },
      },
      series: [
        isDot
          ? {
              type: "scatter",
              symbolSize: 12,
              data: values,
              itemStyle: { color: PRIMARY },
            }
          : {
              type: "bar",
              data: values,
              itemStyle: { color: PRIMARY, borderRadius: [0, 5, 5, 0] },
            },
      ],
    };
  }

  if (activeType === "lollipop") {
    return {
      backgroundColor: "transparent",
      title: baseTitle,
      tooltip: { ...baseTooltip, trigger: "axis" },
      grid: { left: 56, right: 24, top: 52, bottom: 60, containLabel: true },
      xAxis: { type: "category", data: categories, axisLabel: { rotate: categories.length > 6 ? 26 : 0, color: muted, fontSize: 11 }, axisLine: { lineStyle: { color: split } } },
      yAxis: { type: "value", axisLabel: { color: muted, fontSize: 11 }, splitLine: { lineStyle: { color: split } } },
      series: [
        { type: "bar", barWidth: 3, data: values, itemStyle: { color: PRIMARY } },
        { type: "scatter", symbolSize: 11, data: values, itemStyle: { color: PRIMARY } },
      ],
    };
  }

  if (activeType === "pareto") {
    const pairs = categories.map((c, i) => ({ c, v: Math.max(0, values[i]) })).sort((a, b) => b.v - a.v);
    const total = pairs.reduce((s, p) => s + p.v, 0) || 1;
    let running = 0;
    const cumPct = pairs.map((p) => {
      running += p.v;
      return Number(((running / total) * 100).toFixed(1));
    });
    return {
      backgroundColor: "transparent",
      title: baseTitle,
      tooltip: { ...baseTooltip, trigger: "axis" },
      grid: { left: 56, right: 52, top: 52, bottom: 60, containLabel: true },
      xAxis: { type: "category", data: pairs.map((p) => p.c), axisLabel: { rotate: pairs.length > 6 ? 26 : 0, color: muted, fontSize: 11 }, axisLine: { lineStyle: { color: split } } },
      yAxis: [
        { type: "value", axisLabel: { color: muted, fontSize: 11 }, splitLine: { lineStyle: { color: split } } },
        { type: "value", max: 100, axisLabel: { color: "#EF4444", formatter: "{value}%", fontSize: 11 }, splitLine: { show: false } },
      ],
      series: [
        { name: spec.y, type: "bar", data: pairs.map((p) => p.v), itemStyle: { color: PRIMARY, borderRadius: [4, 4, 0, 0] } },
        { name: "Cumulative %", type: "line", yAxisIndex: 1, smooth: true, data: cumPct, lineStyle: { color: NEGATIVE_COLOR, width: 2.5 }, itemStyle: { color: NEGATIVE_COLOR } },
      ],
    };
  }

  if (activeType === "waterfall") {
    let running = 0;
    const offsets: number[] = [];
    const bars: { value: number; itemStyle: { color: string; borderRadius: number[] } }[] = [];
    values.forEach((v) => {
      const start = v >= 0 ? running : running + v;
      offsets.push(start);
      running += v;
      bars.push({
        value: Math.abs(v),
        itemStyle: { color: v >= 0 ? CUMULATIVE_COLOR : NEGATIVE_COLOR, borderRadius: [4, 4, 0, 0] },
      });
    });
    return {
      backgroundColor: "transparent",
      title: baseTitle,
      tooltip: { ...baseTooltip, trigger: "axis" },
      grid: { left: 56, right: 24, top: 52, bottom: 60, containLabel: true },
      xAxis: { type: "category", data: [...categories, "Total"], axisLabel: { rotate: categories.length > 5 ? 26 : 0, color: muted, fontSize: 11 }, axisLine: { lineStyle: { color: split } } },
      yAxis: { type: "value", axisLabel: { color: muted, fontSize: 11 }, splitLine: { lineStyle: { color: split } } },
      series: [
        { type: "bar", stack: "wf", silent: true, itemStyle: { color: "transparent" }, data: [...offsets, 0] },
        {
          type: "bar",
          stack: "wf",
          data: [...bars, { value: Number(running.toFixed(2)), itemStyle: { color: TOTAL_COLOR, borderRadius: [4, 4, 0, 0] } }],
        },
      ],
    };
  }

  if (activeType === "cumulative_histogram" || activeType === "ecdf") {
    let acc = 0;
    const total = values.reduce((a, b) => a + b, 0) || 1;
    const seriesVals = values.map((v) => {
      acc += v;
      return activeType === "ecdf" ? Number(((acc / total) * 100).toFixed(1)) : Number(acc.toFixed(2));
    });
    return {
      backgroundColor: "transparent",
      title: baseTitle,
      tooltip: { ...baseTooltip, trigger: "axis" },
      grid: { left: 56, right: 24, top: 52, bottom: 60, containLabel: true },
      xAxis: { type: "category", data: categories, axisLabel: { rotate: categories.length > 6 ? 26 : 0, color: muted, fontSize: 11 }, axisLine: { lineStyle: { color: split } } },
      yAxis: { type: "value", max: activeType === "ecdf" ? 100 : undefined, axisLabel: { color: muted, fontSize: 11, formatter: activeType === "ecdf" ? "{value}%" : "{value}" }, splitLine: { lineStyle: { color: split } } },
      series: [
        {
          type: activeType === "ecdf" ? "line" : "bar",
          step: activeType === "ecdf" ? "end" : false,
          data: seriesVals,
          itemStyle: { color: "#10B981", borderRadius: [5, 5, 0, 0] },
          lineStyle: { color: "#10B981", width: 2.5 },
        },
      ],
    };
  }

  if (activeType === "boxplot") {
    const sorted = [...values].sort((a, b) => a - b);
    const box = [
      Number((sorted[0] ?? 0).toFixed(2)),
      Number(quantile(sorted, 0.25).toFixed(2)),
      Number(quantile(sorted, 0.5).toFixed(2)),
      Number(quantile(sorted, 0.75).toFixed(2)),
      Number((sorted[sorted.length - 1] ?? 0).toFixed(2)),
    ];
    return {
      backgroundColor: "transparent",
      title: baseTitle,
      tooltip: { ...baseTooltip, trigger: "item" },
      grid: { left: 60, right: 32, top: 52, bottom: 44, containLabel: true },
      xAxis: { type: "category", data: [spec.y], axisLabel: { color: muted } },
      yAxis: { type: "value", axisLabel: { color: muted }, splitLine: { lineStyle: { color: split } } },
      series: [
        {
          type: "boxplot",
          data: [box],
          itemStyle: { color: isDark ? "rgba(245, 245, 245, 0.14)" : "rgba(17, 17, 17, 0.10)", borderColor: PRIMARY, borderWidth: 2 },
        },
      ],
    };
  }

  if (activeType === "heatmap") {
    const maxV = Math.max(...values, 1);
    const minV = Math.min(...values, 0);
    return {
      backgroundColor: "transparent",
      title: baseTitle,
      tooltip: { ...baseTooltip, position: "top" },
      grid: { left: 56, right: 24, top: 52, bottom: 72, containLabel: true },
      xAxis: { type: "category", data: categories, axisLabel: { rotate: categories.length > 6 ? 26 : 0, color: muted, fontSize: 10 } },
      yAxis: { type: "category", data: [spec.y], axisLabel: { color: muted, fontSize: 11 } },
      visualMap: { min: minV, max: maxV, calculable: true, orient: "horizontal", left: "center", bottom: 4, inRange: { color: ["#DBEAFE", "#2563EB", "#1E3A8A"] }, textStyle: { color: muted, fontSize: 10 } },
      series: [{ type: "heatmap", data: values.map((v, i) => [i, 0, v]), label: { show: categories.length <= 10, color: fg, fontSize: 10 } }],
    };
  }

  if (activeType === "scatter" || activeType === "bubble") {
    const pts = spec.data.map((d) => [Number(d[spec.x]) || 0, Number(d[spec.y]) || 0]);
    const maxY = Math.max(...pts.map((p) => Math.abs(p[1])), 1);
    return {
      backgroundColor: "transparent",
      color: CHART_PALETTE,
      title: baseTitle,
      tooltip: { ...baseTooltip, trigger: "item" },
      grid: { left: 60, right: 32, top: 52, bottom: 52, containLabel: true },
      xAxis: { type: "value", name: spec.x, nameLocation: "middle", nameGap: 30, axisLabel: { color: muted }, nameTextStyle: { color: muted }, splitLine: { lineStyle: { color: split } } },
      yAxis: { type: "value", name: spec.y, axisLabel: { color: muted }, nameTextStyle: { color: muted }, splitLine: { lineStyle: { color: split } } },
      series: [
        {
          type: "scatter",
          data: pts,
          symbolSize: (val: number[]) => (activeType === "bubble" ? Math.max(8, Math.min(42, (Math.abs(val[1]) / maxY) * 40)) : 10),
          itemStyle: { color: PRIMARY, opacity: 0.72 },
        },
      ],
    };
  }

  if (activeType === "parallel") {
    const pts = spec.data.slice(0, 80).map((d) => [Number(d[spec.x]) || 0, Number(d[spec.y]) || 0]);
    return {
      backgroundColor: "transparent",
      title: baseTitle,
      tooltip: { ...baseTooltip },
      parallelAxis: [
        { dim: 0, name: spec.x },
        { dim: 1, name: spec.y },
      ],
      parallel: { left: "10%", right: "10%", top: 60, bottom: 28, parallelAxisDefault: { nameTextStyle: { color: fg, fontSize: 11 }, axisLabel: { color: muted } } },
      series: [{ type: "parallel", lineStyle: { width: 1.5, opacity: 0.55, color: "#06B6D4" }, data: pts }],
    };
  }

  // Default: bar, line, area, step, histogram
  const isLine = activeType === "line" || activeType === "area" || activeType === "step";
  const isArea = activeType === "area";
  const isStep = activeType === "step";
  const isHist = activeType === "histogram";

  return {
    backgroundColor: "transparent",
    color: CHART_PALETTE,
    title: baseTitle,
    tooltip: { ...baseTooltip, trigger: "axis" },
    grid: { left: 56, right: 24, top: 52, bottom: 60, containLabel: true },
    xAxis: {
      type: "category",
      data: categories,
      axisLabel: { rotate: categories.length > 6 ? 26 : 0, color: muted, fontSize: 11 },
      axisLine: { lineStyle: { color: split } },
    },
    yAxis: {
      type: "value",
      axisLabel: { color: muted, fontSize: 11 },
      splitLine: { lineStyle: { color: split } },
    },
    series: [
      {
        type: isLine ? "line" : "bar",
        smooth: activeType === "line" || isArea,
        step: isStep ? "middle" : false,
        data: values,
        barMaxWidth: 42,
        areaStyle: isArea
          ? {
              color: new echarts.graphic.LinearGradient(0, 0, 0, 1, [
                { offset: 0, color: isDark ? "rgba(245, 245, 245, 0.26)" : "rgba(17, 17, 17, 0.20)" },
                { offset: 1, color: isDark ? "rgba(245, 245, 245, 0.02)" : "rgba(17, 17, 17, 0.02)" },
              ]),
            }
          : undefined,
        lineStyle: isLine ? { color: PRIMARY, width: 2.5 } : undefined,
        itemStyle: isLine
          ? { color: PRIMARY }
          : {
              color: isHist ? HIST_COLOR : PRIMARY,
              borderRadius: [4, 4, 0, 0],
            },
      },
    ],
  };
}

function ChartCanvas({
  spec,
  activeType,
  isDark,
  className,
  onReady,
}: {
  spec: ChartSpec;
  activeType: ChartSpec["type"];
  isDark: boolean;
  className: string;
  onReady?: (chart: echarts.ECharts | null) => void;
}) {
  const containerRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const el = containerRef.current;
    if (!el || !spec?.data?.length) return;
    const chart = echarts.init(el);
    chart.setOption(buildOption(spec, activeType, isDark));
    onReady?.(chart);
    const observer = new ResizeObserver(() => chart.resize());
    observer.observe(el);
    return () => {
      onReady?.(null);
      observer.disconnect();
      chart.dispose();
    };
  }, [spec, activeType, isDark]);

  return <div ref={containerRef} className={className} />;
}

export default function EChartView({ spec }: { spec: ChartSpec }) {
  const [isDark, setIsDark] = useState(true);
  const [expanded, setExpanded] = useState(false);
  const [chartType, setChartType] = useState<ChartSpec["type"]>(spec.type);
  const [typeMenuOpen, setTypeMenuOpen] = useState(false);
  const menuRef = useRef<HTMLDivElement | null>(null);
  const chartInstRef = useRef<echarts.ECharts | null>(null);

  useEffect(() => {
    setChartType(spec.type);
  }, [spec.type]);

  useEffect(() => {
    const sync = () => setIsDark(document.documentElement.classList.contains("dark"));
    sync();
    window.addEventListener("emma-theme-change", sync);
    return () => window.removeEventListener("emma-theme-change", sync);
  }, []);

  useEffect(() => {
    if (!expanded) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setExpanded(false);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [expanded]);

  useEffect(() => {
    if (!typeMenuOpen) return;
    const onClick = (e: MouseEvent) => {
      if (menuRef.current && !menuRef.current.contains(e.target as Node)) setTypeMenuOpen(false);
    };
    document.addEventListener("mousedown", onClick);
    return () => document.removeEventListener("mousedown", onClick);
  }, [typeMenuOpen]);

  function exportPng() {
    const inst = chartInstRef.current;
    if (!inst) return;
    const url = inst.getDataURL({ type: "png", pixelRatio: 2, backgroundColor: isDark ? "#0d0d0d" : "#ffffff" });
    const a = document.createElement("a");
    a.href = url;
    a.download = `${(spec.title || "emma_chart").replace(/[^a-z0-9_-]+/gi, "_")}.png`;
    a.click();
  }

  const shape = spec.type === "scatter" || spec.type === "bubble" || spec.type === "parallel" ? "xy_numeric" : "categorical";
  const compatible = getCompatibleChartTypes(shape);
  const grouped = compatible.reduce<Record<VizCategory, typeof compatible>>((acc, item) => {
    (acc[item.category] ||= []).push(item);
    return acc;
  }, {} as Record<VizCategory, typeof compatible>);
  const currentLabel = CHART_CATALOGUE.find((t) => t.id === chartType)?.label || chartType;

  const fullscreenModal =
    expanded && typeof document !== "undefined"
      ? createPortal(
          <div
            className="animate-fade-in fixed inset-0 z-[100] flex items-center justify-center bg-black/50 p-4 backdrop-blur-sm sm:p-8"
            onClick={() => setExpanded(false)}
          >
            <div
              className="relative flex h-[86vh] w-[94vw] max-w-6xl flex-col rounded-2xl border border-neutral-200 bg-white p-6 shadow-2xl"
              onClick={(e) => e.stopPropagation()}
            >
              <button
                type="button"
                onClick={() => setExpanded(false)}
                className="press absolute right-4 top-4 z-10 inline-flex items-center gap-1 rounded-md border border-neutral-200 bg-white px-2.5 py-1 text-[11px] font-medium text-neutral-700 hover:border-black hover:text-black"
                aria-label="Close expanded chart"
              >
                <Minimize2 className="h-3.5 w-3.5" /> Close
              </button>
              <ChartCanvas spec={spec} activeType={chartType} isDark={isDark} className="h-full w-full flex-1" />
            </div>
          </div>,
          document.body
        )
      : null;

  return (
    <>
      <div className="relative rounded-xl border border-neutral-200 bg-white p-4">
        <div className="absolute right-3 top-3 z-10 flex items-center gap-1.5">
          <div ref={menuRef} className="relative">
            <button
              type="button"
              onClick={() => setTypeMenuOpen((v) => !v)}
              className="press inline-flex items-center gap-1 rounded-md border border-neutral-200 bg-white px-2 py-1 text-[11px] font-medium text-neutral-600 hover:border-black hover:text-black"
              title="Change chart type (25+ visualizations)"
            >
              <span>{currentLabel}</span>
              <ChevronDown className="h-3 w-3" />
            </button>
            {typeMenuOpen && (
              <div className="animate-pop-in absolute right-0 top-8 z-30 max-h-80 w-52 overflow-y-auto rounded-xl border border-neutral-200 bg-white p-1.5 text-xs shadow-xl">
                {(Object.entries(grouped) as [VizCategory, typeof compatible][]).map(([cat, items]) => (
                  <div key={cat} className="mb-1.5 last:mb-0">
                    <div className="px-2 py-1 text-[10px] font-semibold uppercase tracking-wider text-neutral-400">
                      {cat}
                    </div>
                    {items.map((t) => (
                      <button
                        key={t.id}
                        type="button"
                        onClick={() => {
                          setChartType(t.id);
                          setTypeMenuOpen(false);
                        }}
                        className={`flex w-full items-center rounded-lg px-2 py-1.5 text-left ${
                          chartType === t.id
                            ? "bg-black font-medium text-white"
                            : "text-neutral-700 hover:bg-neutral-100 hover:text-black"
                        }`}
                      >
                        {t.label}
                      </button>
                    ))}
                  </div>
                ))}
              </div>
            )}
          </div>
          <button
            type="button"
            onClick={exportPng}
            className="press inline-flex items-center gap-1 rounded-md border border-neutral-200 bg-white px-2 py-1 text-[11px] font-medium text-neutral-600 hover:border-black hover:text-black"
            title="Download chart as PNG"
            aria-label="Download PNG"
          >
            <Download className="h-3 w-3" /> PNG
          </button>
          <button
            type="button"
            onClick={() => setExpanded(true)}
            className="press inline-flex items-center gap-1 rounded-md border border-neutral-200 bg-white px-2 py-1 text-[11px] font-medium text-neutral-600 hover:border-black hover:text-black"
            title="Expand chart"
            aria-label="Expand chart"
          >
            <Maximize2 className="h-3 w-3" /> Expand
          </button>
        </div>
        <ChartCanvas
          spec={spec}
          activeType={chartType}
          isDark={isDark}
          className="h-[360px] w-full sm:h-[400px]"
          onReady={(inst) => {
            chartInstRef.current = inst;
          }}
        />
      </div>
      {fullscreenModal}
    </>
  );
}
