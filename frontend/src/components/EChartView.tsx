"use client";

import { useEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import * as echarts from "echarts";
import { Maximize2, Minimize2 } from "lucide-react";
import type { ChartSpec } from "@/types";

function ChartCanvas({ spec, isDark, className }: { spec: ChartSpec; isDark: boolean; className: string }) {
  const containerRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const el = containerRef.current;
    if (!el || !spec?.data?.length) return;

    const fg = isDark ? "#ffffff" : "#000000";
    const muted = isDark ? "#a3a3a3" : "#525252";
    const split = isDark ? "#262626" : "#f0f0f0";
    const tooltipBg = isDark ? "#171717" : "#ffffff";
    const tooltipBorder = isDark ? "#333333" : "#e5e5e5";

    const chart = echarts.init(el);
    const categories = spec.data.map((d) => String(d[spec.x] ?? ""));
    const values = spec.data.map((d) => {
      const raw = d[spec.y];
      return typeof raw === "number" ? raw : Number(raw) || 0;
    });

    let option: echarts.EChartsOption;
    if (spec.type === "pie") {
      option = {
        backgroundColor: "transparent",
        title: { text: spec.title, left: "center", textStyle: { fontSize: 14, fontWeight: 600, color: fg } },
        tooltip: { trigger: "item", backgroundColor: tooltipBg, borderColor: tooltipBorder, textStyle: { color: fg } },
        series: [
          {
            type: "pie",
            radius: ["40%", "68%"],
            label: { color: muted },
            data: spec.data.map((d) => ({ name: String(d[spec.x] ?? ""), value: Number(d[spec.y]) || 0 })),
          },
        ],
      };
    } else if (spec.type === "scatter") {
      option = {
        backgroundColor: "transparent",
        title: { text: spec.title, left: "center", textStyle: { fontSize: 14, fontWeight: 600, color: fg } },
        tooltip: { trigger: "item", backgroundColor: tooltipBg, borderColor: tooltipBorder, textStyle: { color: fg } },
        grid: { left: 64, right: 32, top: 56, bottom: 56, containLabel: true },
        xAxis: { type: "value", name: spec.x, axisLabel: { color: muted }, nameTextStyle: { color: muted }, splitLine: { lineStyle: { color: split } } },
        yAxis: { type: "value", name: spec.y, axisLabel: { color: muted }, nameTextStyle: { color: muted }, splitLine: { lineStyle: { color: split } } },
        series: [
          {
            type: "scatter",
            data: spec.data.map((d) => [Number(d[spec.x]) || 0, Number(d[spec.y]) || 0]),
            symbolSize: 8,
            itemStyle: { color: fg },
          },
        ],
      };
    } else {
      option = {
        backgroundColor: "transparent",
        title: { text: spec.title, left: "center", textStyle: { fontSize: 14, fontWeight: 600, color: fg } },
        tooltip: { trigger: "axis", backgroundColor: tooltipBg, borderColor: tooltipBorder, textStyle: { color: fg } },
        grid: { left: 64, right: 32, top: 56, bottom: 64, containLabel: true },
        xAxis: {
          type: "category",
          data: categories,
          axisLabel: { rotate: categories.length > 8 ? 30 : 0, color: muted },
          axisLine: { lineStyle: { color: split } },
        },
        yAxis: {
          type: "value",
          axisLabel: { color: muted },
          splitLine: { lineStyle: { color: split } },
        },
        series: [
          {
            type: spec.type === "line" ? "line" : "bar",
            smooth: spec.type === "line",
            data: values,
            itemStyle: { color: fg, borderRadius: spec.type === "bar" || spec.type === "histogram" ? [6, 6, 0, 0] : 0 },
            lineStyle: { color: fg, width: 2 },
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
  }, [spec, isDark]);

  return <div ref={containerRef} className={className} />;
}

export default function EChartView({ spec }: { spec: ChartSpec }) {
  const [isDark, setIsDark] = useState(true);
  const [expanded, setExpanded] = useState(false);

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

  const fullscreenModal =
    expanded && typeof document !== "undefined"
      ? createPortal(
          <div
            className="animate-fade-in fixed inset-0 z-[100] flex items-center justify-center bg-black/50 p-4 backdrop-blur-sm sm:p-8"
            onClick={() => setExpanded(false)}
          >
            <div
              className="relative flex h-[86vh] w-full max-w-6xl flex-col rounded-2xl border border-neutral-200 bg-white p-6 shadow-2xl"
              onClick={(e) => e.stopPropagation()}
            >
              <button
                type="button"
                onClick={() => setExpanded(false)}
                className="press absolute right-4 top-4 z-10 inline-flex items-center gap-1.5 rounded-lg border border-neutral-200 bg-white px-2.5 py-1.5 text-xs font-medium text-neutral-700 hover:bg-neutral-100 hover:text-black"
                aria-label="Close fullscreen chart"
              >
                <Minimize2 className="h-3.5 w-3.5" />
                <span>Close</span>
              </button>
              <ChartCanvas spec={spec} isDark={isDark} className="min-h-0 w-full flex-1" />
            </div>
          </div>,
          document.body
        )
      : null;

  return (
    <>
      <div className="relative mt-4 rounded-2xl border border-neutral-200 bg-white p-4">
        <button
          type="button"
          onClick={() => setExpanded(true)}
          className="press absolute right-3 top-3 z-10 inline-flex items-center gap-1 rounded-lg border border-neutral-200 bg-white px-2 py-1 text-[11px] font-medium text-neutral-700 hover:bg-neutral-100 hover:text-black"
          aria-label="Expand chart"
          title="Expand chart"
        >
          <Maximize2 className="h-3.5 w-3.5" />
          <span>Expand</span>
        </button>
        <ChartCanvas spec={spec} isDark={isDark} className="h-[380px] w-full sm:h-[420px]" />
      </div>
      {fullscreenModal}
    </>
  );
}
