"use client";

import { useState } from "react";
import { Plus, Trash2, X } from "lucide-react";
import { api } from "@/lib/api";
import type { KPIItem, Workspace } from "@/types";

interface Props {
  workspace: Workspace;
  onSaved: (ws: Workspace) => void;
  onClose: () => void;
}

export default function ContextModal({ workspace, onSaved, onClose }: Props) {
  const [name, setName] = useState(workspace.name);
  const [industry, setIndustry] = useState(workspace.industry);
  const [summary, setSummary] = useState(workspace.company_summary);
  const [goals, setGoals] = useState(workspace.goals);
  const [fiscalStart, setFiscalStart] = useState(workspace.fiscal_year_start || "January");
  const [kpis, setKpis] = useState<KPIItem[]>(workspace.kpis || []);
  const [glossaryText, setGlossaryText] = useState(
    Object.entries(workspace.glossary || {})
      .map(([k, v]) => `${k}: ${v}`)
      .join("\n")
  );
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");

  async function save(e: React.FormEvent) {
    e.preventDefault();
    setSaving(true);
    setError("");
    const glossary: Record<string, string> = {};
    for (const line of glossaryText.split("\n")) {
      const idx = line.indexOf(":");
      if (idx > 0) {
        const k = line.slice(0, idx).trim();
        const v = line.slice(idx + 1).trim();
        if (k) glossary[k] = v;
      }
    }
    try {
      const updated = await api.updateWorkspace(workspace.id, {
        name,
        industry,
        company_summary: summary,
        kpis: kpis.filter((k) => k.name.trim()),
        glossary,
        goals,
        fiscal_year_start: fiscalStart,
      });
      onSaved(updated);
      onClose();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to save workspace context.");
    } finally {
      setSaving(false);
    }
  }

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/40 p-4 backdrop-blur-sm">
      <div className="max-h-[90vh] w-full max-w-2xl overflow-y-auto rounded-3xl bg-white p-6 shadow-xl">
        <div className="mb-4 flex items-center justify-between">
          <div>
            <h2 className="text-lg font-semibold text-zinc-950">Company & Domain Context</h2>
            <p className="text-xs text-zinc-500">EMMA injects this into every analysis, KPI rollup, and business discussion.</p>
          </div>
          <button type="button" onClick={onClose} className="rounded-lg p-1.5 text-zinc-400 hover:bg-zinc-100 hover:text-zinc-700">
            <X className="h-5 w-5" />
          </button>
        </div>

        <form onSubmit={save} className="space-y-4 text-sm">
          <div className="grid gap-3 sm:grid-cols-2">
            <label className="space-y-1">
              <span className="text-xs font-medium text-zinc-600">Workspace / Company Name</span>
              <input value={name} onChange={(e) => setName(e.target.value)} className="w-full rounded-xl border border-zinc-300 px-3 py-2" />
            </label>
            <label className="space-y-1">
              <span className="text-xs font-medium text-zinc-600">Industry</span>
              <input value={industry} onChange={(e) => setIndustry(e.target.value)} placeholder="e.g., B2B SaaS, Retail" className="w-full rounded-xl border border-zinc-300 px-3 py-2" />
            </label>
          </div>

          <label className="block space-y-1">
            <span className="text-xs font-medium text-zinc-600">Company Overview & Business Model</span>
            <textarea rows={2} value={summary} onChange={(e) => setSummary(e.target.value)} placeholder="What do you sell, to whom, and how do you make money?" className="w-full rounded-xl border border-zinc-300 px-3 py-2" />
          </label>

          <div className="grid gap-3 sm:grid-cols-3">
            <label className="block space-y-1 sm:col-span-2">
              <span className="text-xs font-medium text-zinc-600">Current Goals / Benchmarks</span>
              <input value={goals} onChange={(e) => setGoals(e.target.value)} placeholder="e.g., Reduce churn < 4%, grow Q2 ARR by 20%" className="w-full rounded-xl border border-zinc-300 px-3 py-2" />
            </label>
            <label className="block space-y-1">
              <span className="text-xs font-medium text-zinc-600">Fiscal Year Starts</span>
              <input value={fiscalStart} onChange={(e) => setFiscalStart(e.target.value)} className="w-full rounded-xl border border-zinc-300 px-3 py-2" />
            </label>
          </div>

          <div className="space-y-2">
            <div className="flex items-center justify-between">
              <span className="text-xs font-medium text-zinc-600">KPI Definitions</span>
              <button
                type="button"
                onClick={() => setKpis((prev) => [...prev, { name: "", formula: "", target: "" }])}
                className="inline-flex items-center gap-1 rounded-lg border border-zinc-200 px-2.5 py-1 text-xs font-medium hover:bg-zinc-50"
              >
                <Plus className="h-3.5 w-3.5" /> Add KPI
              </button>
            </div>
            {kpis.map((kpi, i) => (
              <div key={i} className="grid grid-cols-[1fr_1.4fr_0.8fr_auto] gap-2">
                <input
                  placeholder="KPI (e.g. MRR)"
                  value={kpi.name}
                  onChange={(e) => setKpis((prev) => prev.map((x, idx) => (idx === i ? { ...x, name: e.target.value } : x)))}
                  className="rounded-lg border border-zinc-300 px-2.5 py-1.5 text-xs"
                />
                <input
                  placeholder="Formula / logic"
                  value={kpi.formula}
                  onChange={(e) => setKpis((prev) => prev.map((x, idx) => (idx === i ? { ...x, formula: e.target.value } : x)))}
                  className="rounded-lg border border-zinc-300 px-2.5 py-1.5 text-xs"
                />
                <input
                  placeholder="Target"
                  value={kpi.target}
                  onChange={(e) => setKpis((prev) => prev.map((x, idx) => (idx === i ? { ...x, target: e.target.value } : x)))}
                  className="rounded-lg border border-zinc-300 px-2.5 py-1.5 text-xs"
                />
                <button
                  type="button"
                  onClick={() => setKpis((prev) => prev.filter((_, idx) => idx !== i))}
                  className="rounded-lg p-1.5 text-zinc-400 hover:bg-rose-50 hover:text-rose-600"
                >
                  <Trash2 className="h-4 w-4" />
                </button>
              </div>
            ))}
          </div>

          <label className="block space-y-1">
            <span className="text-xs font-medium text-zinc-600">Business Glossary (one `term: meaning` per line)</span>
            <textarea
              rows={3}
              value={glossaryText}
              onChange={(e) => setGlossaryText(e.target.value)}
              placeholder={"active_user: Logged in at least once in last 30 days\nstatus_3: Churned enterprise account"}
              className="w-full rounded-xl border border-zinc-300 px-3 py-2 font-mono text-xs"
            />
          </label>

          {error && <p className="rounded-xl bg-rose-50 px-3 py-2 text-xs text-rose-700">{error}</p>}

          <div className="flex justify-end gap-2 pt-2">
            <button type="button" onClick={onClose} className="rounded-xl border border-zinc-200 px-4 py-2 text-xs font-medium hover:bg-zinc-50">
              Cancel
            </button>
            <button type="submit" disabled={saving} className="rounded-xl bg-zinc-950 px-4 py-2 text-xs font-medium text-white hover:bg-zinc-800 disabled:opacity-50">
              {saving ? "Saving..." : "Save Context"}
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}
