"use client";

import { useEffect, useRef } from "react";
import * as echarts from "echarts";
import type { ChartSpec } from "@/types";

export default function EChartView({ spec }: { spec: ChartSpec }) {
  const containerRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const el = containerRef.current;
    if (!el || !spec?.data?.length) return;

    const chart = echarts.init(el);
    const categories = spec.data.map((d) => String(d[spec.x] ?? ""));
    const values = spec.data.map((d) => {
      const raw = d[spec.y];
      return typeof raw === "number" ? raw : Number(raw) || 0;
    });

    let option: echarts.EChartsOption;
    if (spec.type === "pie") {
      option = {
        title: { text: spec.title, left: "center", textStyle: { fontSize: 14, fontWeight: 600 } },
        tooltip: { trigger: "item" },
        series: [
          {
            type: "pie",
            radius: ["40%", "68%"],
            data: spec.data.map((d) => ({ name: String(d[spec.x] ?? ""), value: Number(d[spec.y]) || 0 })),
          },
        ],
      };
    } else if (spec.type === "scatter") {
      option = {
        title: { text: spec.title, left: "center", textStyle: { fontSize: 14, fontWeight: 600 } },
        tooltip: { trigger: "item" },
        grid: { left: 56, right: 24, top: 48, bottom: 48 },
        xAxis: { type: "value", name: spec.x },
        yAxis: { type: "value", name: spec.y },
        series: [
          {
            type: "scatter",
            data: spec.data.map((d) => [Number(d[spec.x]) || 0, Number(d[spec.y]) || 0]),
            symbolSize: 8,
            itemStyle: { color: "#000000" },
          },
        ],
      };
    } else {
      option = {
        title: { text: spec.title, left: "center", textStyle: { fontSize: 14, fontWeight: 600, color: "#000000" } },
        tooltip: { trigger: "axis" },
        grid: { left: 56, right: 24, top: 48, bottom: 56 },
        xAxis: { type: "category", data: categories, axisLabel: { rotate: categories.length > 8 ? 30 : 0, color: "#525252" } },
        yAxis: { type: "value", axisLabel: { color: "#525252" } },
        series: [
          {
            type: spec.type === "line" ? "line" : "bar",
            smooth: spec.type === "line",
            data: values,
            itemStyle: { color: "#000000", borderRadius: spec.type === "bar" || spec.type === "histogram" ? [6, 6, 0, 0] : 0 },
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
  }, [spec]);

  return (
    <div className="mt-3 rounded-xl border border-neutral-200 bg-white p-3">
      <div ref={containerRef} className="h-[340px] w-full" />
    </div>
  );
}
