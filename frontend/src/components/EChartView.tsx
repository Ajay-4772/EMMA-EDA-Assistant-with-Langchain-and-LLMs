"use client";

import { useEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import * as echarts from "echarts";
import { ChevronDown, Maximize2, Minimize2 } from "lucide-react";
import type { ChartSpec } from "@/types";

const CHART_PALETTE = [
  "#2563EB", // royal blue
  "#10B981", // emerald
  "#F59E0B", // amber
  "#EF4444", // coral red
  "#8B5CF6", // violet
  "#06B6D4", // cyan
  "#EC4899", // rose
  "#6366F1", // indigo
  "#14B8A6", // teal
  "#F97316", // orange
];

const CATEGORICAL_TYPES: { id: ChartSpec["type"]; label: string }[] = [
  { id: "bar", label: "Bar" },
  { id: "horizontal_bar", label: "Horizontal Bar" },
  { id: "line", label: "Line" },
  { id: "area", label: "Area" },
  { id: "pie", label: "Pie" },
  { id: "donut", label: "Donut" },
  { id: "funnel", label: "Funnel" },
  { id: "treemap", label: "Treemap" },
  { id: "radar", label: "Radar" },
];

function shortLabel(val: unknown): string {
  const s = String(val ?? "");
  return s.length > 18 ? s.slice(0, 16) + "…" : s;
}

function ChartCanvas({ spec, activeType, isDark, className }: { spec: ChartSpec; activeType: ChartSpec["type"]; isDark: boolean; className: string }) {
  const containerRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const el = containerRef.current;
    if (!el || !spec?.data?.length) return;

    const fg = isDark ? "#ffffff" : "#0a0a0a";
    const muted = isDark ? "#a3a3a3" : "#525252";
    const split = isDark ? "#262626" : "#f0f0f0";
    const tooltipBg = isDark ? "#171717" : "#ffffff";
    const tooltipBorder = isDark ? "#333333" : "#e5e5e5";

    const chart = echarts.init(el);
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

    const baseTitle = { text: spec.title, left: "center" as const, textStyle: { fontSize: 14, fontWeight: 600, color: fg } };
    const baseTooltip = { backgroundColor: tooltipBg, borderColor: tooltipBorder, textStyle: { color: fg } };

    let option: echarts.EChartsOption;

    if (activeType === "pie" || activeType === "donut") {
      option = {
        backgroundColor: "transparent",
        color: CHART_PALETTE,
        title: baseTitle,
        tooltip: { ...baseTooltip, trigger: "item", formatter: "{b}: {c} ({d}%)" },
        legend: { bottom: 0, textStyle: { color: muted, fontSize: 11 } },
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
    } else if (activeType === "funnel") {
      option = {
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
    } else if (activeType === "treemap") {
      option = {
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
    } else if (activeType === "radar") {
      const maxVal = Math.max(...values, 1) * 1.15;
      option = {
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
    } else if (activeType === "horizontal_bar") {
      option = {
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
          {
            type: "bar",
            data: values.map((v, i) => ({
              value: v,
              itemStyle: { color: CHART_PALETTE[i % CHART_PALETTE.length], borderRadius: [0, 6, 6, 0] },
            })),
          },
        ],
      };
    } else if (activeType === "scatter") {
      option = {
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
            data: spec.data.map((d) => [Number(d[spec.x]) || 0, Number(d[spec.y]) || 0]),
            symbolSize: 10,
            itemStyle: { color: "#2563EB", opacity: 0.78 },
          },
        ],
      };
    } else {
      const isLine = activeType === "line" || activeType === "area";
      const isArea = activeType === "area";
      const isHist = activeType === "histogram";
      option = {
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
            smooth: isLine,
            data: isLine
              ? values
              : values.map((v, i) => ({
                  value: v,
                  itemStyle: {
                    color: isHist ? "#6366F1" : CHART_PALETTE[i % CHART_PALETTE.length],
                    borderRadius: [6, 6, 0, 0],
                  },
                })),
            areaStyle: isArea
              ? {
                  color: new echarts.graphic.LinearGradient(0, 0, 0, 1, [
                    { offset: 0, color: "rgba(37, 99, 235, 0.35)" },
                    { offset: 1, color: "rgba(37, 99, 235, 0.03)" },
                  ]),
                }
              : undefined,
            lineStyle: isLine ? { color: "#2563EB", width: 2.5 } : undefined,
            itemStyle: isLine ? { color: "#2563EB" } : undefined,
          },
        ],
      };
    }

    chart.setOption(option);
    const observer = new ResizeObserver(() => chart.resize());
    observer.observe(el);

    return () => {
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

  const canSwitchType = spec.type !== "scatter";
  const currentLabel =
    CATEGORICAL_TYPES.find((t) => t.id === chartType)?.label ||
    (chartType === "histogram" ? "Histogram" : "Scatter");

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
          {canSwitchType && (
            <div ref={menuRef} className="relative">
              <button
                type="button"
                onClick={() => setTypeMenuOpen((v) => !v)}
                className="press inline-flex items-center gap-1 rounded-md border border-neutral-200 bg-white px-2 py-1 text-[11px] font-medium text-neutral-600 hover:border-black hover:text-black"
                title="Change chart type"
              >
                <span>{currentLabel}</span>
                <ChevronDown className="h-3 w-3" />
              </button>
              {typeMenuOpen && (
                <div className="animate-pop-in absolute right-0 top-8 z-30 w-36 rounded-xl border border-neutral-200 bg-white p-1 text-xs shadow-xl">
                  {CATEGORICAL_TYPES.map((t) => (
                    <button
                      key={t.id}
                      type="button"
                      onClick={() => {
                        setChartType(t.id);
                        setTypeMenuOpen(false);
                      }}
                      className={`flex w-full items-center rounded-lg px-2.5 py-1.5 text-left ${
                        chartType === t.id
                          ? "bg-black font-medium text-white"
                          : "text-neutral-700 hover:bg-neutral-100 hover:text-black"
                      }`}
                    >
                      {t.label}
                    </button>
                  ))}
                </div>
              )}
            </div>
          )}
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
        <ChartCanvas spec={spec} activeType={chartType} isDark={isDark} className="h-[360px] w-full sm:h-[400px]" />
      </div>
      {fullscreenModal}
    </>
  );
}
