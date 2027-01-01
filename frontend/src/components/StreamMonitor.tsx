"use client";

import { useEffect, useState } from "react";
import { Activity, AlertTriangle, MessageSquarePlus, Plus, RefreshCw } from "lucide-react";
import { API_BASE, api } from "@/lib/api";
import type { StreamSource, StreamStats } from "@/types";

interface Props {
  workspaceId: string;
  streams: StreamSource[];
  onStreamCreated: (stream: StreamSource) => void;
  onInvestigate: (prompt: string) => void;
}

export default function StreamMonitor({ workspaceId, streams, onStreamCreated, onInvestigate }: Props) {
  const [name, setName] = useState("");
  const [activeId, setActiveId] = useState<string | null>(streams[0]?.id ?? null);
  const [stats, setStats] = useState<StreamStats | null>(null);
  const [creating, setCreating] = useState(false);

  const activeStream = streams.find((s) => s.id === activeId) || streams[0] || null;

  async function createStream(e: React.FormEvent) {
    e.preventDefault();
    if (!name.trim()) return;
    setCreating(true);
    try {
      const s = await api.createStream(workspaceId, name.trim());
      setName("");
      onStreamCreated(s);
      setActiveId(s.id);
    } finally {
      setCreating(false);
    }
  }

  async function loadStats(id: string) {
    try {
      const data = await api.getStreamStats(id, 60);
      setStats(data);
    } catch {
      setStats(null);
    }
  }

  useEffect(() => {
    if (!activeStream) return;
    loadStats(activeStream.id);
    const es = new EventSource(`${API_BASE}/streams/${activeStream.id}/events`, { withCredentials: true });
    es.onmessage = () => loadStats(activeStream.id);
    return () => es.close();
  }, [activeStream?.id]);

  return (
    <div className="mx-auto w-full max-w-5xl space-y-5 overflow-y-auto p-6 sm:p-8">
      <div className="glass-card animate-fade-up flex flex-wrap items-center justify-between gap-4 rounded-[24px] p-5">
        <div>
          <h2 className="flex items-center gap-2 font-serif text-2xl font-medium text-claude-ink">
            <Activity className="h-5 w-5 text-emerald-700" /> Live Streaming Monitor
          </h2>
          <p className="mt-0.5 text-xs text-claude-muted">
            Zero-cost webhook ingestion into DuckDB rolling windows · SSE feed · z-score anomaly alerts
          </p>
        </div>

        <form onSubmit={createStream} className="flex items-center gap-2">
          <input
            placeholder="New stream name…"
            value={name}
            onChange={(e) => setName(e.target.value)}
            className="rounded-full border border-claude-border bg-white/80 px-4 py-1.5 text-xs outline-none focus:border-claude-accent/60"
          />
          <button
            type="submit"
            disabled={creating || !name.trim()}
            className="btn-morph inline-flex items-center gap-1 rounded-full bg-claude-ink px-4 py-1.5 text-xs font-medium text-[#fcfbf8] hover:bg-[#32302b] disabled:opacity-50"
          >
            <Plus className="h-3.5 w-3.5" /> Create Stream
          </button>
        </form>
      </div>

      {streams.length === 0 ? (
        <div className="glass-card animate-fade-up rounded-[24px] border border-dashed border-claude-border p-10 text-center text-xs text-claude-muted">
          Create a stream above to get a free webhook ingest endpoint. No Kafka cluster required.
        </div>
      ) : (
        <>
          <div className="flex flex-wrap gap-2">
            {streams.map((s) => (
              <button
                key={s.id}
                type="button"
                onClick={() => setActiveId(s.id)}
                className={`btn-morph rounded-full border px-3.5 py-1.5 text-xs font-medium ${
                  activeStream?.id === s.id
                    ? "border-claude-ink bg-claude-ink text-[#fcfbf8]"
                    : "border-claude-border bg-white/75 text-claude-ink hover:bg-white"
                }`}
              >
                {s.name} ({s.event_count})
              </button>
            ))}
          </div>

          {activeStream && (
            <div className="space-y-4">
              <div className="glass-card animate-fade-up rounded-[24px] p-5">
                <div className="mb-2 flex items-center justify-between">
                  <span className="font-serif text-sm font-medium text-claude-ink">Webhook Ingest Command (curl)</span>
                  <button
                    type="button"
                    onClick={() => loadStats(activeStream.id)}
                    className="btn-morph inline-flex items-center gap-1 rounded-full px-2.5 py-1 text-xs text-claude-muted hover:bg-white hover:text-claude-ink"
                  >
                    <RefreshCw className="h-3.5 w-3.5" /> Refresh
                  </button>
                </div>
                <pre className="overflow-x-auto rounded-2xl bg-[#1f1e1b] p-3.5 font-mono text-[11px] leading-relaxed text-[#f2efe8]">
{`curl -X POST "${API_BASE}/streams/${activeStream.id}/ingest" \\
  -H "Content-Type: application/json" \\
  -H "X-Stream-Token: ${activeStream.ingest_token}" \\
  -d '{"metric": "order_value", "value": 149.99}'`}
                </pre>
              </div>

              {stats && (
                <>
                  <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                    <MetricCard label="Events (60m)" value={stats.event_count.toLocaleString()} />
                    <MetricCard label="Avg Value" value={stats.avg_value ?? "—"} />
                    <MetricCard label="Min / Max" value={stats.min_value !== null ? `${stats.min_value} / ${stats.max_value}` : "—"} />
                    <MetricCard label="Anomalies (|z|≥2.5)" value={String(stats.anomalies.length)} accent={stats.anomalies.length > 0} />
                  </div>

                  {stats.anomalies.length > 0 && (
                    <div className="animate-fade-up rounded-[24px] border border-rose-200/80 bg-rose-50/75 p-5 text-xs text-rose-900 backdrop-blur-md">
                      <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
                        <div className="flex items-center gap-1.5 font-serif text-base font-medium">
                          <AlertTriangle className="h-4 w-4 text-rose-700" /> Anomaly Alerts Detected
                        </div>
                        <button
                          type="button"
                          onClick={() => {
                            const top = stats.anomalies[0];
                            const prompt =
                              `Live stream "${activeStream.name}" triggered ${stats.anomalies.length} anomaly alert(s) ` +
                              `in the last ${stats.window_minutes}m (avg=${stats.avg_value}, min=${stats.min_value}, max=${stats.max_value}). ` +
                              `Most severe spike: metric "${top.metric}" = ${top.value} (z=${top.z_score}) at ${top.event_ts}. ` +
                              `Help me diagnose root causes, assess business risk, and list immediate verification checks.`;
                            onInvestigate(prompt);
                          }}
                          className="btn-morph inline-flex items-center gap-1.5 rounded-full bg-rose-700 px-3.5 py-1.5 text-[11px] font-medium text-white hover:bg-rose-800"
                        >
                          <MessageSquarePlus className="h-3.5 w-3.5" /> Investigate in Chat
                        </button>
                      </div>
                      <ul className="space-y-1 font-mono">
                        {stats.anomalies.map((a, i) => (
                          <li key={i}>{a.event_ts} — {a.metric}={a.value} (z={a.z_score})</li>
                        ))}
                      </ul>
                    </div>
                  )}

                  <div className="glass-card animate-fade-up rounded-[24px] p-5">
                    <h3 className="mb-2.5 font-serif text-base font-medium text-claude-ink">Recent Events</h3>
                    {stats.recent_events.length === 0 ? (
                      <p className="text-xs text-claude-muted">Waiting for incoming events…</p>
                    ) : (
                      <div className="max-h-60 divide-y divide-claude-border/60 overflow-y-auto text-xs">
                        {stats.recent_events.map((ev, i) => (
                          <div key={i} className="flex items-center justify-between py-2 font-mono">
                            <span className="text-claude-muted">{ev.event_ts}</span>
                            <span className="font-semibold text-claude-ink">{ev.metric}</span>
                            <span className="text-claude-ink/80">{ev.value ?? "—"}</span>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                </>
              )}
            </div>
          )}
        </>
      )}
    </div>
  );
}

function MetricCard({ label, value, accent = false }: { label: string; value: string | number; accent?: boolean }) {
  return (
    <div
      className={`animate-fade-up rounded-2xl border p-4 backdrop-blur-md ${
        accent ? "border-rose-200/80 bg-rose-50/75" : "glass-card"
      }`}
    >
      <div className="text-[11px] text-claude-muted">{label}</div>
      <div className={`mt-1 font-serif text-2xl font-medium ${accent ? "text-rose-700" : "text-claude-ink"}`}>
        {value}
      </div>
    </div>
  );
}
