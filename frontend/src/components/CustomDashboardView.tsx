"use client";

import { useEffect, useState } from "react";
import { LayoutGrid, PinOff, Printer, RefreshCw } from "lucide-react";
import { api } from "@/lib/api";
import DataTable from "./DataTable";
import EChartView from "./EChartView";

type PinItem = Awaited<ReturnType<typeof api.listPins>>["pins"][number];

interface Props {
  workspaceId: string;
}

export default function CustomDashboardView({ workspaceId }: Props) {
  const [pins, setPins] = useState<PinItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [busyId, setBusyId] = useState<string | null>(null);

  async function loadPins() {
    setLoading(true);
    setError("");
    try {
      const res = await api.listPins(workspaceId);
      setPins(res.pins);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load pinned dashboard.");
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    loadPins();
  }, [workspaceId]);

  async function handleUnpin(id: string) {
    setBusyId(id);
    try {
      await api.deletePin(id);
      setPins((prev) => prev.filter((p) => p.id !== id));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to unpin item.");
    } finally {
      setBusyId(null);
    }
  }

  return (
    <div className="w-full flex-1 space-y-6 overflow-y-auto px-6 pb-10 pt-16 sm:px-8">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-neutral-200 pb-4 print:border-0">
        <div>
          <h2 className="text-xl font-semibold tracking-tight text-black">Custom KPI Dashboard</h2>
          <p className="mt-0.5 text-xs text-neutral-500">
            Charts and tables pinned from your EMMA chats — saved per workspace.
          </p>
        </div>
        <div className="flex items-center gap-2 print:hidden">
          <button
            type="button"
            onClick={loadPins}
            className="press inline-flex items-center gap-1.5 rounded-lg border border-neutral-200 bg-white px-3 py-1.5 text-xs font-medium text-black hover:bg-neutral-100"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} /> Refresh
          </button>
          {pins.length > 0 && (
            <button
              type="button"
              onClick={() => window.print()}
              className="press inline-flex items-center gap-1.5 rounded-lg bg-black px-3 py-1.5 text-xs font-medium text-white hover:bg-neutral-800"
            >
              <Printer className="h-3.5 w-3.5" /> Print / PDF
            </button>
          )}
        </div>
      </div>

      {error && (
        <div className="rounded-lg border border-red-200 bg-red-50 px-4 py-2 text-xs text-red-700">{error}</div>
      )}

      {loading ? (
        <div className="py-16 text-center text-sm text-neutral-500">Loading pinned insights...</div>
      ) : pins.length === 0 ? (
        <div className="rounded-2xl border border-dashed border-neutral-300 bg-neutral-50 p-12 text-center">
          <LayoutGrid className="mx-auto mb-3 h-7 w-7 text-neutral-400" />
          <div className="text-sm font-medium text-black">No pinned charts yet</div>
          <p className="mx-auto mt-1 max-w-md text-xs text-neutral-500">
            Click <strong>Pin</strong> under any chart or table in Chat to save it here for stakeholder reviews and presentations.
          </p>
        </div>
      ) : (
        <div className="grid gap-5 lg:grid-cols-2">
          {pins.map((p) => (
            <article key={p.id} className="rounded-xl border border-neutral-200 bg-white p-4">
              <div className="mb-3 flex items-start justify-between gap-2">
                <div className="min-w-0">
                  <h3 className="truncate text-sm font-semibold text-black">{p.title}</h3>
                  <p className="text-[11px] text-neutral-500">
                    Pinned {new Date(p.created_at).toLocaleString()}
                  </p>
                </div>
                <button
                  type="button"
                  disabled={busyId === p.id}
                  onClick={() => handleUnpin(p.id)}
                  className="press inline-flex shrink-0 items-center gap-1 rounded-md border border-neutral-200 px-2 py-1 text-[11px] text-neutral-600 hover:border-red-200 hover:bg-red-50 hover:text-red-600 print:hidden"
                  title="Unpin from dashboard"
                >
                  <PinOff className="h-3 w-3" /> Unpin
                </button>
              </div>
              {p.item_type === "kpi" && p.value_text && (
                <div className="py-4">
                  <div className="text-3xl font-semibold tabular-nums text-black">{p.value_text}</div>
                  {p.sub_text && <div className="mt-1 text-xs text-neutral-500">{p.sub_text}</div>}
                </div>
              )}
              {p.chart && <EChartView spec={p.chart} />}
              {!p.chart && p.table && p.table.length > 0 && <DataTable rows={p.table} />}
            </article>
          ))}
        </div>
      )}
    </div>
  );
}
