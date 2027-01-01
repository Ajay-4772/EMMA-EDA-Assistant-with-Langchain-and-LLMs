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
    <div className="animate-fade-in fixed inset-0 z-50 flex items-center justify-center bg-claude-ink/25 p-4 backdrop-blur-md">
      <div className="glass-panel animate-scale-in max-h-[90vh] w-full max-w-2xl overflow-y-auto rounded-[30px] p-7">
        <div className="mb-5 flex items-center justify-between">
          <div>
            <h2 className="font-serif text-2xl font-medium text-claude-ink">Company &amp; Domain Context</h2>
            <p className="mt-0.5 text-xs text-claude-muted">
              Injected into every analysis, KPI rollup, and business discussion.
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="btn-morph rounded-full p-2 text-claude-muted hover:bg-white/70 hover:text-claude-ink"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <form onSubmit={save} className="space-y-4 text-sm">
          <div className="grid gap-3 sm:grid-cols-2">
            <label className="space-y-1">
              <span className="text-xs font-medium text-claude-muted">Workspace / Company Name</span>
              <input
                value={name}
                onChange={(e) => setName(e.target.value)}
                className="w-full rounded-2xl border border-claude-border bg-white/80 px-3.5 py-2.5 text-sm outline-none focus:border-claude-accent/60"
              />
            </label>
            <label className="space-y-1">
              <span className="text-xs font-medium text-claude-muted">Industry</span>
              <input
                value={industry}
                onChange={(e) => setIndustry(e.target.value)}
                placeholder="e.g., B2B SaaS, Retail"
                className="w-full rounded-2xl border border-claude-border bg-white/80 px-3.5 py-2.5 text-sm outline-none focus:border-claude-accent/60"
              />
            </label>
          </div>

          <label className="block space-y-1">
            <span className="text-xs font-medium text-claude-muted">Company Overview &amp; Business Model</span>
            <textarea
              rows={2}
              value={summary}
              onChange={(e) => setSummary(e.target.value)}
              placeholder="What do you sell, to whom, and how do you make money?"
              className="w-full rounded-2xl border border-claude-border bg-white/80 px-3.5 py-2.5 text-sm outline-none focus:border-claude-accent/60"
            />
          </label>

          <div className="grid gap-3 sm:grid-cols-3">
            <label className="block space-y-1 sm:col-span-2">
              <span className="text-xs font-medium text-claude-muted">Current Goals / Benchmarks</span>
              <input
                value={goals}
                onChange={(e) => setGoals(e.target.value)}
                placeholder="e.g., Reduce churn < 4%, grow Q2 ARR by 20%"
                className="w-full rounded-2xl border border-claude-border bg-white/80 px-3.5 py-2.5 text-sm outline-none focus:border-claude-accent/60"
              />
            </label>
            <label className="block space-y-1">
              <span className="text-xs font-medium text-claude-muted">Fiscal Year Starts</span>
              <input
                value={fiscalStart}
                onChange={(e) => setFiscalStart(e.target.value)}
                className="w-full rounded-2xl border border-claude-border bg-white/80 px-3.5 py-2.5 text-sm outline-none focus:border-claude-accent/60"
              />
            </label>
          </div>

          <div className="space-y-2">
            <div className="flex items-center justify-between">
              <span className="text-xs font-medium text-claude-muted">KPI Definitions</span>
              <button
                type="button"
                onClick={() => setKpis((prev) => [...prev, { name: "", formula: "", target: "" }])}
                className="btn-morph inline-flex items-center gap-1 rounded-full border border-claude-border bg-white/80 px-3 py-1 text-xs font-medium text-claude-ink hover:bg-white"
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
                  className="rounded-xl border border-claude-border bg-white/80 px-3 py-1.5 text-xs outline-none focus:border-claude-accent/60"
                />
                <input
                  placeholder="Formula / logic"
                  value={kpi.formula}
                  onChange={(e) => setKpis((prev) => prev.map((x, idx) => (idx === i ? { ...x, formula: e.target.value } : x)))}
                  className="rounded-xl border border-claude-border bg-white/80 px-3 py-1.5 text-xs outline-none focus:border-claude-accent/60"
                />
                <input
                  placeholder="Target"
                  value={kpi.target}
                  onChange={(e) => setKpis((prev) => prev.map((x, idx) => (idx === i ? { ...x, target: e.target.value } : x)))}
                  className="rounded-xl border border-claude-border bg-white/80 px-3 py-1.5 text-xs outline-none focus:border-claude-accent/60"
                />
                <button
                  type="button"
                  onClick={() => setKpis((prev) => prev.filter((_, idx) => idx !== i))}
                  className="rounded-xl p-1.5 text-claude-muted hover:bg-rose-50 hover:text-rose-600"
                >
                  <Trash2 className="h-4 w-4" />
                </button>
              </div>
            ))}
          </div>

          <label className="block space-y-1">
            <span className="text-xs font-medium text-claude-muted">Business Glossary (one `term: meaning` per line)</span>
            <textarea
              rows={3}
              value={glossaryText}
              onChange={(e) => setGlossaryText(e.target.value)}
              placeholder={"active_user: Logged in at least once in last 30 days\nstatus_3: Churned enterprise account"}
              className="w-full rounded-2xl border border-claude-border bg-white/80 px-3.5 py-2.5 font-mono text-xs outline-none focus:border-claude-accent/60"
            />
          </label>

          {error && <p className="rounded-2xl bg-rose-50 px-3.5 py-2 text-xs text-rose-700">{error}</p>}

          <div className="flex justify-end gap-2 pt-2">
            <button
              type="button"
              onClick={onClose}
              className="btn-morph rounded-full border border-claude-border bg-white/75 px-4 py-2 text-xs font-medium text-claude-ink hover:bg-white"
            >
              Cancel
            </button>
            <button
              type="submit"
              disabled={saving}
              className="btn-morph rounded-full bg-claude-ink px-5 py-2 text-xs font-medium text-[#fcfbf8] hover:bg-[#32302b] disabled:opacity-50"
            >
              {saving ? "Saving…" : "Save Context"}
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}
