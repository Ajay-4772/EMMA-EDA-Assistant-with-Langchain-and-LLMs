export interface User {
  id: string;
  email: string;
  name: string;
  role: string;
}

export interface KPIItem {
  name: string;
  formula: string;
  target: string;
}

export interface Workspace {
  id: string;
  name: string;
  industry: string;
  company_summary: string;
  kpis: KPIItem[];
  glossary: Record<string, string>;
  goals: string;
  fiscal_year_start: string;
  updated_at: string;
}

export interface ColumnProfile {
  name: string;
  type: string;
  null_count: number;
  null_percent: number;
  distinct_count: number;
  samples: unknown[];
  min?: number | null;
  max?: number | null;
  mean?: number | null;
  stddev?: number | null;
}

export interface GapFinding {
  severity: "high" | "medium" | "low";
  category: string;
  column: string | null;
  title: string;
  detail: string;
  recommendation: string;
}

export interface DatasetProfile {
  row_count: number;
  column_count: number;
  missing_percent: number;
  duplicate_rows: number;
  duplicate_percent: number;
  health_score: number;
  columns: ColumnProfile[];
  preview: Record<string, unknown>[];
}

export interface Dataset {
  id: string;
  workspace_id: string;
  name: string;
  source_type: string;
  file_format: string;
  row_count: number;
  column_count: number;
  health_score: number;
  created_at: string;
  profile?: DatasetProfile;
  gaps?: GapFinding[];
}

export interface ConnectorInfo {
  id: string;
  name: string;
  category: string;
  cost_tier: string;
  status: string;
  description: string;
  required_fields: string[];
}

export interface StreamSource {
  id: string;
  workspace_id: string;
  name: string;
  connector_type: string;
  ingest_token: string;
  event_count: number;
  last_event_at: string | null;
  created_at: string;
}

export interface StreamStats {
  window_minutes: number;
  event_count: number;
  avg_value: number | null;
  min_value: number | null;
  max_value: number | null;
  recent_events: {
    event_ts: string;
    metric: string;
    value: number | null;
    payload: Record<string, unknown>;
  }[];
  anomalies: {
    event_ts: string;
    metric: string;
    value: number;
    z_score: number;
  }[];
}

export interface ChartSpec {
  type:
    | "bar"
    | "horizontal_bar"
    | "grouped_bar"
    | "stacked_bar"
    | "stacked_bar_100"
    | "lollipop"
    | "dot_plot"
    | "pareto"
    | "line"
    | "area"
    | "step"
    | "moving_avg"
    | "pie"
    | "donut"
    | "polar_bar"
    | "gauge"
    | "radar"
    | "funnel"
    | "treemap"
    | "sunburst"
    | "waterfall"
    | "sankey"
    | "scatter"
    | "bubble"
    | "histogram"
    | "cumulative_histogram"
    | "ecdf"
    | "density_kde"
    | "boxplot"
    | "heatmap"
    | "correlation_matrix"
    | "parallel";
  title: string;
  x: string;
  y: string;
  groupBy?: string;
  data: Record<string, unknown>[];
}

export interface ProofCardData {
  source: string;
  dataset_id?: string;
  dataset_sha256?: string | null;
  sql: string | null;
  row_count: number;
  total_dataset_rows?: number;
  truncated: boolean;
  exact?: boolean;
  execution_ms?: number;
  executed_at?: string;
  referenced_columns?: string[];
  warnings: string[];
  assumptions: string[];
  provider: string;
  model: string;
  mode: "analyst" | "executive";
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  mode: "analyst" | "executive";
  content: string;
  table: Record<string, unknown>[] | null;
  chart: ChartSpec | null;
  proof: ProofCardData | null;
  followups: string[];
  created_at: string;
}

export interface ChatSummary {
  id: string;
  workspace_id: string;
  dataset_id: string | null;
  title: string;
  created_at: string;
  updated_at: string;
}
