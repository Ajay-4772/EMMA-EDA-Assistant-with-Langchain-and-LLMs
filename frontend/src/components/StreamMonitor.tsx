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
    <div className="space-y-5 overflow-y-auto p-6">
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-zinc-200 bg-white p-5">
        <div>
          <h2 className="flex items-center gap-2 text-lg font-semibold text-zinc-950">
            <Activity className="h-5 w-5 text-emerald-600" /> Live Streaming Monitor
          </h2>
          <p className="text-xs text-zinc-500">Zero-cost webhook ingestion into DuckDB rolling windows + SSE live feed + z-score anomaly detection.</p>
        </div>

        <form onSubmit={createStream} className="flex items-center gap-2">
          <input
            placeholder="New stream name..."
            value={name}
            onChange={(e) => setName(e.target.value)}
            className="rounded-xl border border-zinc-300 px-3 py-1.5 text-xs outline-none focus:border-zinc-900"
          />
          <button
            type="submit"
            disabled={creating || !name.trim()}
            className="inline-flex items-center gap-1 rounded-xl bg-zinc-950 px-3 py-1.5 text-xs font-medium text-white hover:bg-zinc-800 disabled:opacity-50"
          >
            <Plus className="h-3.5 w-3.5" /> Create Stream
          </button>
        </form>
      </div>

      {streams.length === 0 ? (
        <div className="rounded-2xl border border-dashed border-zinc-300 bg-white p-8 text-center text-xs text-zinc-500">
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
                className={`rounded-xl border px-3 py-2 text-xs font-medium transition ${
                  activeStream?.id === s.id
                    ? "border-zinc-950 bg-zinc-950 text-white"
                    : "border-zinc-200 bg-white text-zinc-700 hover:bg-zinc-50"
                }`}
              >
                {s.name} ({s.event_count})
              </button>
            ))}
          </div>

          {activeStream && (
            <div className="space-y-4">
              <div className="rounded-2xl border border-zinc-200 bg-white p-4">
                <div className="mb-1 flex items-center justify-between">
                  <span className="text-xs font-semibold text-zinc-700">Webhook Ingest Command (curl)</span>
                  <button
                    type="button"
                    onClick={() => loadStats(activeStream.id)}
                    className="inline-flex items-center gap-1 text-xs text-zinc-500 hover:text-zinc-900"
                  >
                    <RefreshCw className="h-3.5 w-3.5" /> Refresh
                  </button>
                </div>
                <pre className="overflow-x-auto rounded-xl bg-zinc-950 p-3 font-mono text-[11px] text-zinc-100">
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
                    <div className="rounded-2xl border border-rose-200 bg-rose-50 p-4 text-xs text-rose-900">
                      <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
                        <div className="flex items-center gap-1.5 font-semibold">
                          <AlertTriangle className="h-4 w-4" /> Anomaly Alerts Detected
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
                          className="inline-flex items-center gap-1 rounded-lg bg-rose-700 px-2.5 py-1 text-[11px] font-medium text-white hover:bg-rose-800"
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

                  <div className="rounded-2xl border border-zinc-200 bg-white p-4">
                    <h3 className="mb-2 text-xs font-semibold text-zinc-800">Recent Events</h3>
                    {stats.recent_events.length === 0 ? (
                      <p className="text-xs text-zinc-500">Waiting for events...</p>
                    ) : (
                      <div className="max-h-60 overflow-y-auto divide-y divide-zinc-100 text-xs">
                        {stats.recent_events.map((ev, i) => (
                          <div key={i} className="flex items-center justify-between py-2 font-mono">
                            <span className="text-zinc-500">{ev.event_ts}</span>
                            <span className="font-semibold text-zinc-900">{ev.metric}</span>
                            <span className="text-zinc-700">{ev.value ?? "—"}</span>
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
    <div className={`rounded-2xl border p-4 ${accent ? "border-rose-200 bg-rose-50" : "border-zinc-200 bg-white"}`}>
      <div className="text-[11px] text-zinc-500">{label}</div>
      <div className={`mt-1 text-xl font-semibold ${accent ? "text-rose-700" : "text-zinc-950"}`}>{value}</div>
    </div>
  );
}
