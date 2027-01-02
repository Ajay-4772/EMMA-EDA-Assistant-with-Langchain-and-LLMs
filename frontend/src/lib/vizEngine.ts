import type { ChartSpec } from "@/types";

export type VizCategory =
  | "Basic & Comparison"
  | "Trend & Time-Series"
  | "Distribution & Stats"
  | "Composition & Hierarchy"
  | "Relationship & Multivariate";

export interface ChartDefinition {
  id: ChartSpec["type"];
  label: string;
  category: VizCategory;
  shape: "categorical" | "numeric_single" | "xy_numeric";
  description: string;
}

export const CHART_CATALOGUE: ChartDefinition[] = [
  // Basic & Comparison
  { id: "bar", label: "Bar Chart", category: "Basic & Comparison", shape: "categorical", description: "Compare values across categories" },
  { id: "horizontal_bar", label: "Horizontal Bar", category: "Basic & Comparison", shape: "categorical", description: "Rank categories with long labels" },
  { id: "grouped_bar", label: "Grouped Bar", category: "Basic & Comparison", shape: "categorical", description: "Side-by-side comparison across 2 categories" },
  { id: "stacked_bar", label: "Stacked Bar", category: "Basic & Comparison", shape: "categorical", description: "Stacked breakdown across 2 categories" },
  { id: "stacked_bar_100", label: "100% Stacked Bar", category: "Basic & Comparison", shape: "categorical", description: "Normalized percentage share per group" },
  { id: "lollipop", label: "Lollipop Chart", category: "Basic & Comparison", shape: "categorical", description: "Minimalist stem-and-dot ranking" },
  { id: "dot_plot", label: "Dot Plot", category: "Basic & Comparison", shape: "categorical", description: "Clean Cleveland-style dot comparison" },
  { id: "pareto", label: "Pareto Chart (80/20)", category: "Basic & Comparison", shape: "categorical", description: "Bars + cumulative percentage line" },
  { id: "polar_bar", label: "Radial Bar", category: "Basic & Comparison", shape: "categorical", description: "Circular polar bar comparison" },
  { id: "gauge", label: "KPI Gauge", category: "Basic & Comparison", shape: "categorical", description: "Single headline total vs max scale" },
  // Trend & Time-Series
  { id: "line", label: "Line Chart", category: "Trend & Time-Series", shape: "categorical", description: "Track values across order or time" },
  { id: "area", label: "Area Chart", category: "Trend & Time-Series", shape: "categorical", description: "Emphasize magnitude under a trend" },
  { id: "step", label: "Step Chart", category: "Trend & Time-Series", shape: "categorical", description: "Discrete jumps between intervals" },
  { id: "moving_avg", label: "Moving Average + Bands", category: "Trend & Time-Series", shape: "categorical", description: "Rolling 3-point average with volatility band" },
  // Distribution & Statistical
  { id: "histogram", label: "Histogram", category: "Distribution & Stats", shape: "numeric_single", description: "Frequency distribution in buckets" },
  { id: "cumulative_histogram", label: "Cumulative Histogram", category: "Distribution & Stats", shape: "numeric_single", description: "Running total across value buckets" },
  { id: "ecdf", label: "ECDF Plot", category: "Distribution & Stats", shape: "numeric_single", description: "Empirical cumulative distribution (0-100%)" },
  { id: "density_kde", label: "Density / KDE Plot", category: "Distribution & Stats", shape: "numeric_single", description: "Smoothed Gaussian kernel density curve" },
  { id: "boxplot", label: "Box-and-Whisker", category: "Distribution & Stats", shape: "numeric_single", description: "Min, Q1, median, Q3, and max spread" },
  // Composition & Hierarchy
  { id: "pie", label: "Pie Chart", category: "Composition & Hierarchy", shape: "categorical", description: "Part-to-whole percentage share" },
  { id: "donut", label: "Donut Chart", category: "Composition & Hierarchy", shape: "categorical", description: "Modern ring part-to-whole share" },
  { id: "treemap", label: "Treemap", category: "Composition & Hierarchy", shape: "categorical", description: "Nested proportional area blocks" },
  { id: "sunburst", label: "Sunburst Chart", category: "Composition & Hierarchy", shape: "categorical", description: "Radial proportional share view" },
  { id: "funnel", label: "Funnel Chart", category: "Composition & Hierarchy", shape: "categorical", description: "Descending stage or rank drop-off" },
  { id: "waterfall", label: "Waterfall Chart", category: "Composition & Hierarchy", shape: "categorical", description: "Cumulative running build-up" },
  { id: "sankey", label: "Sankey Flow", category: "Composition & Hierarchy", shape: "categorical", description: "Flow between source & target categories" },
  { id: "radar", label: "Radar / Spider", category: "Composition & Hierarchy", shape: "categorical", description: "Multi-axis profile comparison" },
  // Relationship & Multivariate
  { id: "scatter", label: "Scatter Plot", category: "Relationship & Multivariate", shape: "xy_numeric", description: "Correlation between two metrics" },
  { id: "bubble", label: "Bubble Chart", category: "Relationship & Multivariate", shape: "xy_numeric", description: "Magnitude-weighted scatter plot" },
  { id: "heatmap", label: "Value Heatmap", category: "Relationship & Multivariate", shape: "categorical", description: "Color-intensity matrix" },
  { id: "correlation_matrix", label: "Correlation Matrix", category: "Relationship & Multivariate", shape: "xy_numeric", description: "Pearson r across numeric columns" },
  { id: "parallel", label: "Parallel Coordinates", category: "Relationship & Multivariate", shape: "xy_numeric", description: "Compare distributions across axes" },
];

export const CHART_PALETTE = [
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

export type ColKind = "numeric" | "date" | "boolean" | "categorical";

export function classifyColumnType(colType: string, colName: string): ColKind {
  const upper = (colType || "").toUpperCase();
  if (upper.includes("BOOL")) return "boolean";
  if (["DATE", "TIME", "TIMESTAMP"].some((t) => upper.includes(t))) return "date";
  if (["INT", "FLOAT", "DOUBLE", "DECIMAL", "NUMERIC", "REAL", "HUGEINT", "BIGINT", "SMALLINT"].some((t) => upper.includes(t))) {
    return "numeric";
  }
  const lname = (colName || "").toLowerCase();
  if (lname.includes("date") || lname.includes("timestamp")) return "date";
  return "categorical";
}

export function recommendChartTypes(xKind: ColKind, yKind: ColKind | "count"): ChartSpec["type"][] {
  if (xKind === "numeric" && yKind === "numeric") {
    return ["scatter", "bubble", "parallel", "line", "histogram"];
  }
  if (xKind === "date") {
    return ["line", "moving_avg", "area", "step", "bar", "waterfall"];
  }
  if (xKind === "boolean") {
    return ["donut", "pie", "bar", "polar_bar"];
  }
  if (xKind === "numeric" && yKind === "count") {
    return ["histogram", "density_kde", "cumulative_histogram", "ecdf", "boxplot", "bar"];
  }
  return ["bar", "grouped_bar", "stacked_bar", "sankey", "pareto", "donut", "treemap", "funnel", "lollipop", "waterfall"];
}

export function getCompatibleChartTypes(shape: ChartDefinition["shape"]): ChartDefinition[] {
  if (shape === "xy_numeric") {
    return CHART_CATALOGUE.filter((c) => c.shape === "xy_numeric");
  }
  return CHART_CATALOGUE.filter((c) => c.shape !== "xy_numeric");
}
