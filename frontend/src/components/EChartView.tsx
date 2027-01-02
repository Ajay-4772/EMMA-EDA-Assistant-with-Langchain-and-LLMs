"use client";

import { useEffect, useRef, useState } from "react";
import * as echarts from "echarts";
import { Maximize2, Minimize2 } from "lucide-react";
import type { ChartSpec } from "@/types";

export default function EChartView({ spec }: { spec: ChartSpec }) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [isDark, setIsDark] = useState(true);
  const [expanded, setExpanded] = useState(false);

  useEffect(() => {
    const sync = () => setIsDark(document.documentElement.classList.contains("dark"));
    sync();
    window.addEventListener("emma-theme-change", sync);
    return () => window.removeEventListener("emma-theme-change", sync);
  }, []);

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

  return (
    <div
      className={
        expanded
          ? "animate-fade-in fixed inset-4 z-50 flex flex-col rounded-2xl border border-neutral-200 bg-white p-5 shadow-2xl"
          : "relative mt-4 rounded-2xl border border-neutral-200 bg-white p-4"
      }
    >
      <button
        type="button"
        onClick={() => setExpanded((v) => !v)}
        className="press absolute right-3 top-3 z-10 inline-flex items-center gap-1 rounded-lg border border-neutral-200 bg-white px-2 py-1 text-[11px] font-medium text-neutral-700 hover:bg-neutral-100 hover:text-black"
        aria-label={expanded ? "Exit fullscreen chart" : "Expand chart"}
        title={expanded ? "Minimize" : "Expand chart"}
      >
        {expanded ? <Minimize2 className="h-3.5 w-3.5" /> : <Maximize2 className="h-3.5 w-3.5" />}
        <span>{expanded ? "Close" : "Expand"}</span>
      </button>
      <div ref={containerRef} className={expanded ? "min-h-0 w-full flex-1" : "h-[400px] w-full sm:h-[440px]"} />
    </div>
  );
}
