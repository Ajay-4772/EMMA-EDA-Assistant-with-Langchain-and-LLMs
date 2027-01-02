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
      <div className="max-h-[90vh] w-full max-w-3xl overflow-x-hidden overflow-y-auto rounded-2xl border border-neutral-200 bg-white p-6 shadow-xl">
        <div className="mb-5 flex items-center justify-between">
          <div>
            <h2 className="text-lg font-semibold text-black">Company Context</h2>
            <p className="text-xs text-neutral-500">Added to every analysis and business discussion.</p>
          </div>
          <button type="button" onClick={onClose} className="rounded-lg p-1.5 text-neutral-500 hover:bg-neutral-100 hover:text-black">
            <X className="h-4 w-4" />
          </button>
        </div>

        <form onSubmit={save} className="space-y-4 text-sm">
          <div className="grid gap-3 sm:grid-cols-2">
            <label className="space-y-1">
              <span className="text-xs font-medium text-neutral-600">Company / Workspace</span>
              <input value={name} onChange={(e) => setName(e.target.value)} className="w-full rounded-lg border border-neutral-300 px-3 py-2 text-sm outline-none focus:border-black" />
            </label>
            <label className="space-y-1">
              <span className="text-xs font-medium text-neutral-600">Industry</span>
              <input value={industry} onChange={(e) => setIndustry(e.target.value)} placeholder="e.g. SaaS, Retail" className="w-full rounded-lg border border-neutral-300 px-3 py-2 text-sm outline-none focus:border-black" />
            </label>
          </div>

          <label className="block space-y-1">
            <span className="text-xs font-medium text-neutral-600">Overview</span>
            <textarea rows={2} value={summary} onChange={(e) => setSummary(e.target.value)} placeholder="Business model & audience" className="w-full rounded-lg border border-neutral-300 px-3 py-2 text-sm outline-none focus:border-black" />
          </label>

          <div className="grid gap-3 sm:grid-cols-3">
            <label className="block space-y-1 sm:col-span-2">
              <span className="text-xs font-medium text-neutral-600">Goals / Targets</span>
              <input value={goals} onChange={(e) => setGoals(e.target.value)} placeholder="e.g. Churn < 4%" className="w-full rounded-lg border border-neutral-300 px-3 py-2 text-sm outline-none focus:border-black" />
            </label>
            <label className="block space-y-1">
              <span className="text-xs font-medium text-neutral-600">Fiscal Start</span>
              <input value={fiscalStart} onChange={(e) => setFiscalStart(e.target.value)} className="w-full rounded-lg border border-neutral-300 px-3 py-2 text-sm outline-none focus:border-black" />
            </label>
          </div>

          <div className="space-y-2">
            <div className="flex items-center justify-between">
              <span className="text-xs font-medium text-neutral-600">KPIs</span>
              <button
                type="button"
                onClick={() => setKpis((prev) => [...prev, { name: "", formula: "", target: "" }])}
                className="inline-flex items-center gap-1 rounded-lg border border-neutral-300 px-2.5 py-1 text-xs font-medium text-black hover:border-black"
              >
                <Plus className="h-3.5 w-3.5" /> Add
              </button>
            </div>
            {kpis.map((kpi, i) => (
              <div key={i} className="grid grid-cols-1 items-center gap-2 sm:grid-cols-[1fr_1.4fr_0.9fr_auto]">
                <input
                  placeholder="Name"
                  value={kpi.name}
                  onChange={(e) => setKpis((prev) => prev.map((x, idx) => (idx === i ? { ...x, name: e.target.value } : x)))}
                  className="w-full min-w-0 rounded-lg border border-neutral-300 px-2.5 py-1.5 text-xs outline-none focus:border-black"
                />
                <input
                  placeholder="Formula"
                  value={kpi.formula}
                  onChange={(e) => setKpis((prev) => prev.map((x, idx) => (idx === i ? { ...x, formula: e.target.value } : x)))}
                  className="w-full min-w-0 rounded-lg border border-neutral-300 px-2.5 py-1.5 text-xs outline-none focus:border-black"
                />
                <input
                  placeholder="Target"
                  value={kpi.target}
                  onChange={(e) => setKpis((prev) => prev.map((x, idx) => (idx === i ? { ...x, target: e.target.value } : x)))}
                  className="w-full min-w-0 rounded-lg border border-neutral-300 px-2.5 py-1.5 text-xs outline-none focus:border-black"
                />
                <button
                  type="button"
                  onClick={() => setKpis((prev) => prev.filter((_, idx) => idx !== i))}
                  aria-label="Remove KPI"
                  className="justify-self-end rounded-lg p-1.5 text-red-500 transition hover:bg-red-50 hover:text-red-600"
                >
                  <Trash2 className="h-4 w-4" />
                </button>
              </div>
            ))}
          </div>

          <label className="block space-y-1">
            <span className="text-xs font-medium text-neutral-600">Glossary (term: meaning)</span>
            <textarea
              rows={3}
              value={glossaryText}
              onChange={(e) => setGlossaryText(e.target.value)}
              placeholder="active_user: Logged in within last 30 days"
              className="w-full rounded-lg border border-neutral-300 px-3 py-2 font-mono text-xs outline-none focus:border-black"
            />
          </label>

          {error && <p className="rounded-lg bg-neutral-100 px-3 py-2 text-xs text-black">{error}</p>}

          <div className="flex justify-end gap-2 pt-2">
            <button type="button" onClick={onClose} className="rounded-lg border border-neutral-300 px-4 py-2 text-xs font-medium text-black hover:border-black">
              Cancel
            </button>
            <button type="submit" disabled={saving} className="rounded-lg bg-black px-4 py-2 text-xs font-medium text-white hover:bg-neutral-800 disabled:opacity-40">
              {saving ? "Saving..." : "Save"}
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}
