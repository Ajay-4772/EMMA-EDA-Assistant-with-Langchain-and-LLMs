import type {
  ChartSpec,
  ChatMessage,
  ChatSummary,
  ConnectorInfo,
  Dataset,
  KPIItem,
  StreamSource,
  StreamStats,
  User,
  Workspace,
} from "@/types";

// On Vercel deployments, route browser calls through the same-origin `/api/*` proxy
// (configured in next.config.js) so session cookies are 100% first-party and survive
// refresh even in Chrome Incognito / strict third-party cookie blockers.
export const API_BASE =
  typeof window !== "undefined" && window.location.hostname.endsWith(".vercel.app")
    ? "/api"
    : process.env.NEXT_PUBLIC_API_BASE || "http://localhost:8000/api";

async function apiFetch<T>(path: string, init: RequestInit = {}): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${API_BASE}${path}`, {
      credentials: "include",
      headers: {
        ...(init.body instanceof FormData ? {} : { "Content-Type": "application/json" }),
        ...(init.headers || {}),
      },
      ...init,
    });
  } catch {
    throw new Error("Could not reach the server. Please check your connection and try again.");
  }

  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const data = await res.json();
      if (data?.detail) detail = String(data.detail);
    } catch {
      // ignore json parse error
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export const api = {
  // Auth
  signup: (name: string, email: string, password: string) =>
    apiFetch<User>("/auth/signup", { method: "POST", body: JSON.stringify({ name, email, password }) }),
  login: (email: string, password: string) =>
    apiFetch<User>("/auth/login", { method: "POST", body: JSON.stringify({ email, password }) }),
  firebaseLogin: (idToken: string, mode: "login" | "signup" = "login", displayName?: string | null) =>
    apiFetch<User>("/auth/firebase", {
      method: "POST",
      body: JSON.stringify({ id_token: idToken, mode, display_name: displayName || null }),
    }),
  logout: () => apiFetch<{ ok: boolean }>("/auth/logout", { method: "POST" }),
  me: () => apiFetch<User>("/auth/me"),

  // Workspaces (Company Context)
  listWorkspaces: () => apiFetch<{ workspaces: Workspace[] }>("/workspaces"),
  updateWorkspace: (
    id: string,
    payload: {
      name: string;
      industry: string;
      company_summary: string;
      kpis: KPIItem[];
      glossary: Record<string, string>;
      goals: string;
      fiscal_year_start: string;
    }
  ) => apiFetch<Workspace>(`/workspaces/${id}`, { method: "PUT", body: JSON.stringify(payload) }),

  // Datasets & Connectors
  listConnectors: () => apiFetch<{ connectors: ConnectorInfo[] }>("/connectors"),
  testPostgres: (connectionUrl: string) =>
    apiFetch<{ ok: boolean; version: string; table_count: number; tables: string[] }>("/connectors/postgres/test", {
      method: "POST",
      body: JSON.stringify({ connection_url: connectionUrl }),
    }),
  queryPostgres: (connectionUrl: string, sql: string, maxRows = 200) =>
    apiFetch<{ sql: string; columns: string[]; rows: Record<string, unknown>[]; row_count: number; truncated: boolean }>(
      "/connectors/postgres/query",
      { method: "POST", body: JSON.stringify({ connection_url: connectionUrl, sql, max_rows: maxRows }) }
    ),
  analyzeText: (workspaceId: string, name: string, text: string) =>
    apiFetch<{
      summary: {
        total_lines: number;
        non_empty_lines: number;
        unique_lines: number;
        error_count: number;
        warn_count: number;
        error_rate_percent: number;
        levels: Record<string, number>;
        top_signatures: { signature: string; count: number; sample: string }[];
        top_keywords: { keyword: string; count: number }[];
      };
      dataset: Dataset | null;
    }>("/datasets/analyze-text", {
      method: "POST",
      body: JSON.stringify({ workspace_id: workspaceId, name, text, save_as_dataset: true }),
    }),
  listDatasets: (workspaceId: string) => apiFetch<{ datasets: Dataset[] }>(`/workspaces/${workspaceId}/datasets`),
  getDataset: (datasetId: string) => apiFetch<Dataset>(`/datasets/${datasetId}`),
  runEda: (datasetId: string) =>
    apiFetch<{
      row_count: number;
      numeric_summary: {
        column: string;
        count: number;
        null_count?: number;
        null_percent?: number;
        distinct?: number;
        zeros?: number;
        min: number | null;
        p5?: number | null;
        q1?: number | null;
        median: number | null;
        mode?: number | string | null;
        mean: number | null;
        q3?: number | null;
        iqr?: number | null;
        p95: number | null;
        max: number | null;
        variance?: number | null;
        stddev: number | null;
        skewness?: number | null;
        kurtosis?: number | null;
        outliers?: number;
      }[];
      top_categories: {
        column: string;
        distinct_count: number;
        top_values: { value: unknown; count: number; percent: number }[];
      }[];
      correlations: { col_a: string; col_b: string; r: number }[];
    }>(`/datasets/${datasetId}/eda`, { method: "POST" }),
  getDatasetDashboard: (datasetId: string) =>
    apiFetch<{
      dataset_id: string;
      dataset_name: string;
      file_format: string;
      generated_at: string;
      row_count: number;
      column_count: number;
      health_score: number;
      kpis: { label: string; value: string; sub: string }[];
      takeaways: string[];
      charts: (ChartSpec & { subtitle?: string })[];
      column_summary: {
        name: string;
        type: string;
        distinct_count: number;
        null_percent: number;
        min: number | null;
        max: number | null;
        mean: number | null;
      }[];
    }>(`/datasets/${datasetId}/dashboard`),
  exportDashboardUrl: (datasetId: string, fmt: "html" | "json" | "csv") =>
    `${API_BASE}/datasets/${datasetId}/dashboard/export?fmt=${fmt}`,
  qualityCheck: (
    datasetId: string,
    thresholds?: { max_missing_percent?: number; max_duplicate_percent?: number; min_health_score?: number }
  ) =>
    apiFetch<{
      dataset_id: string;
      status: "pass" | "alert";
      row_count: number;
      missing_percent: number;
      duplicate_percent: number;
      health_score: number;
      prev_health_score?: number | null;
      delta_health?: number;
      regression?: boolean;
      alerts: { metric: string; actual: number; threshold: number; message: string }[];
      gap_count: number;
      checked_at: string;
    }>(`/datasets/${datasetId}/quality-check`, {
      method: "POST",
      body: JSON.stringify(thresholds || {}),
    }),
  getQualityHistory: (datasetId: string) =>
    apiFetch<{
      dataset_id: string;
      history: {
        id: string;
        status: "pass" | "alert";
        health_score: number;
        prev_health_score: number | null;
        delta_health: number;
        missing_percent: number;
        duplicate_percent: number;
        regression: boolean;
        alerts: { metric: string; actual: number; threshold: number; message: string }[];
        checked_at: string;
      }[];
    }>(`/datasets/${datasetId}/quality-history`),
  scanWorkspaceQuality: (workspaceId: string) =>
    apiFetch<{
      workspace_id: string;
      scanned: number;
      alerts_found: number;
      results: {
        dataset_id: string;
        dataset_name: string;
        status: "pass" | "alert";
        health_score: number;
        regression: boolean;
        alert_count: number;
      }[];
    }>(`/workspaces/${workspaceId}/quality-scan`, { method: "POST" }),
  listPins: (workspaceId: string) =>
    apiFetch<{
      pins: {
        id: string;
        workspace_id: string;
        title: string;
        item_type: "chart" | "table" | "kpi";
        chart: ChartSpec | null;
        table: Record<string, unknown>[] | null;
        value_text: string | null;
        sub_text: string | null;
        source_chat_id: string | null;
        created_at: string;
      }[];
    }>(`/workspaces/${workspaceId}/pins`),
  createPin: (
    workspaceId: string,
    payload: {
      title: string;
      item_type: "chart" | "table" | "kpi";
      chart?: ChartSpec | null;
      table?: Record<string, unknown>[] | null;
      value_text?: string | null;
      sub_text?: string | null;
      source_chat_id?: string | null;
    }
  ) =>
    apiFetch<{ id: string }>(`/workspaces/${workspaceId}/pins`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  deletePin: (pinId: string) => apiFetch<{ ok: boolean }>(`/pins/${pinId}`, { method: "DELETE" }),
  uploadDataset: (workspaceId: string, file: File) => {
    const form = new FormData();
    form.append("workspace_id", workspaceId);
    form.append("file", file);
    return apiFetch<Dataset>("/datasets/upload", { method: "POST", body: form });
  },
  deleteDataset: (datasetId: string) => apiFetch<{ ok: boolean }>(`/datasets/${datasetId}`, { method: "DELETE" }),
  runSql: (datasetId: string, sql: string) =>
    apiFetch<{ sql: string; columns: string[]; rows: Record<string, unknown>[]; row_count: number; truncated: boolean }>(
      `/datasets/${datasetId}/query`,
      { method: "POST", body: JSON.stringify({ sql }) }
    ),

  // Streams
  listStreams: (workspaceId: string) => apiFetch<{ streams: StreamSource[] }>(`/workspaces/${workspaceId}/streams`),
  createStream: (workspaceId: string, name: string) =>
    apiFetch<StreamSource>("/streams", { method: "POST", body: JSON.stringify({ workspace_id: workspaceId, name }) }),
  getStreamStats: (streamId: string, windowMinutes = 60) =>
    apiFetch<StreamStats>(`/streams/${streamId}/stats?window_minutes=${windowMinutes}`),

  // Chats
  listChats: (workspaceId: string) => apiFetch<{ chats: ChatSummary[] }>(`/workspaces/${workspaceId}/chats`),
  createChat: (workspaceId: string, datasetId: string | null, title = "New analysis") =>
    apiFetch<ChatSummary>("/chats", {
      method: "POST",
      body: JSON.stringify({ workspace_id: workspaceId, dataset_id: datasetId, title }),
    }),
  getChat: (chatId: string) => apiFetch<{ chat: ChatSummary; messages: ChatMessage[] }>(`/chats/${chatId}`),
  sendMessage: (
    chatId: string,
    message: string,
    mode: "analyst" | "executive",
    datasetId: string | null,
    secondaryDatasetId?: string | null
  ) =>
    apiFetch<{ user_message: ChatMessage; assistant_message: ChatMessage }>(`/chats/${chatId}/messages`, {
      method: "POST",
      body: JSON.stringify({
        message,
        mode,
        dataset_id: datasetId,
        secondary_dataset_id: secondaryDatasetId || null,
      }),
    }),
  renameChat: (chatId: string, title: string) =>
    apiFetch<ChatSummary>(`/chats/${chatId}`, {
      method: "PATCH",
      body: JSON.stringify({ title }),
    }),
  deleteChat: (chatId: string) => apiFetch<{ ok: boolean }>(`/chats/${chatId}`, { method: "DELETE" }),
  createShareLink: (chatId: string) =>
    apiFetch<{ token: string; expires_in_seconds: number }>(`/chats/${chatId}/share`, {
      method: "POST",
    }),
  getSharedReport: (token: string) =>
    apiFetch<{
      title: string;
      created_at: string;
      updated_at: string;
      messages: {
        id: string;
        role: "user" | "assistant";
        content: string;
        chart: ChartSpec | null;
        table: Record<string, unknown>[] | null;
        created_at: string;
      }[];
    }>(`/shared/${encodeURIComponent(token)}`),
  exportChatUrl: (chatId: string, fmt: "md" | "json" | "html" = "md") =>
    `${API_BASE}/chats/${chatId}/export?fmt=${fmt}`,

  // Admin Panel (strictly isolated ADMIN session cookie + optional ADMIN_PANEL_PASSWORD unlock)
  adminLogin: (email: string, password: string) =>
    apiFetch<User>("/admin/login", { method: "POST", body: JSON.stringify({ email, password }) }),
  adminLogout: () => apiFetch<{ ok: boolean }>("/admin/logout", { method: "POST" }),
  adminUnlock: (password: string) =>
    apiFetch<{ ok: boolean; password_required?: boolean }>("/admin/unlock", {
      method: "POST",
      body: JSON.stringify({ password }),
    }),
  adminOverview: () =>
    apiFetch<{
      counts: Record<string, number>;
      telemetry: {
        uptime_seconds: number;
        requests_total: number;
        errors_5xx: number;
        status_buckets: Record<string, number>;
        latency_avg_ms: number;
        latency_p95_ms: number;
      };
      query_cache: { entries: number; hits: number; misses: number };
      llm_providers: { id: string; name: string; configured: boolean; model: string }[];
      storage: {
        pooled_free_gb: number;
        estimated_csv_equivalent_gb: number;
        active_default: string;
        providers: { id: string; name: string; free_gb: number; egress_cost: string; status: string }[];
      };
      audit_chain: { valid: boolean; checked: number; broken_at_id?: number };
      viewer: { id: string; email: string; name: string };
    }>("/admin/overview"),
  adminUsers: () =>
    apiFetch<{
      users: {
        id: string;
        email: string;
        name: string;
        role: string;
        created_at: string;
        workspaces: number;
        datasets: number;
        chats: number;
      }[];
    }>("/admin/users"),
  adminUpdateRole: (userId: string, role: "USER" | "ADMIN") =>
    apiFetch<{ id: string; email: string; role: string }>(`/admin/users/${userId}/role`, {
      method: "PATCH",
      body: JSON.stringify({ role }),
    }),
  adminDeleteUser: (userId: string) => apiFetch<{ ok: boolean }>(`/admin/users/${userId}`, { method: "DELETE" }),
  adminAuditLogs: (limit = 50) =>
    apiFetch<{
      logs: {
        id: number;
        action: string;
        target_type: string;
        target_id: string;
        owner_id: string | null;
        detail_json: string;
        entry_hash: string;
        created_at: string;
      }[];
      integrity: { valid: boolean; checked: number; broken_at_id?: number };
    }>(`/admin/audit-logs?limit=${limit}`),
};
