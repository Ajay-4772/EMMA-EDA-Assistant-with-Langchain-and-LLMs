"use client";

import { useState } from "react";
import { api } from "@/lib/api";
import type { User } from "@/types";

export default function AuthView({ onAuthenticated }: { onAuthenticated: (user: User) => void }) {
  const [mode, setMode] = useState<"login" | "signup">("login");
  const [name, setName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    setError("");
    setLoading(true);
    try {
      const user = mode === "signup" ? await api.signup(name, email, password) : await api.login(email, password);
      onAuthenticated(user);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Authentication failed.");
    } finally {
      setLoading(false);
    }
  }

  return (
    <main className="ambient-canvas relative flex min-h-screen items-center justify-center overflow-hidden p-5">
      {/* Subtle morphing liquid orbs */}
      <div className="pointer-events-none absolute -left-24 -top-20 h-80 w-80 animate-orb-drift bg-[#d97757]/15 blur-3xl" />
      <div className="pointer-events-none absolute -bottom-28 -right-20 h-96 w-96 animate-orb-drift-slow bg-[#9db09e]/20 blur-3xl" />

      <section className="glass-panel animate-scale-in relative z-10 w-full max-w-[420px] rounded-[32px] p-8 sm:p-9">
        <div className="mb-7 text-center">
          <div className="mx-auto mb-4 grid h-12 w-12 place-items-center rounded-[18px] bg-claude-accent font-serif text-lg font-semibold text-white shadow-md shadow-claude-accent/25 transition-transform duration-500 hover:scale-105">
            E
          </div>
          <h1 className="font-serif text-3xl font-medium tracking-tight text-claude-ink">
            Welcome to EMMA
          </h1>
          <p className="mt-2 text-sm text-claude-muted">
            Your calm, verifiable AI analytics workbench
          </p>
        </div>

        {/* Morphing segmented control */}
        <div className="relative mb-6 grid grid-cols-2 rounded-2xl border border-claude-border/80 bg-[#efece4]/70 p-1 text-sm">
          <div
            className="pointer-events-none absolute bottom-1 top-1 w-[calc(50%-4px)] rounded-xl bg-white shadow-sm transition-transform duration-300 ease-[cubic-bezier(0.22,1,0.36,1)]"
            style={{ transform: mode === "login" ? "translateX(4px)" : "translateX(calc(100% + 4px))" }}
          />
          <button
            type="button"
            onClick={() => {
              setMode("login");
              setError("");
            }}
            className={`relative z-10 rounded-xl py-2 font-medium transition-colors ${
              mode === "login" ? "text-claude-ink" : "text-claude-muted hover:text-claude-ink"
            }`}
          >
            Log in
          </button>
          <button
            type="button"
            onClick={() => {
              setMode("signup");
              setError("");
            }}
            className={`relative z-10 rounded-xl py-2 font-medium transition-colors ${
              mode === "signup" ? "text-claude-ink" : "text-claude-muted hover:text-claude-ink"
            }`}
          >
            Create account
          </button>
        </div>

        <form onSubmit={handleSubmit} className="space-y-3.5">
          {mode === "signup" && (
            <div className="animate-fade-up">
              <input
                id="auth-name"
                name="name"
                type="text"
                autoComplete="name"
                placeholder="Your name"
                value={name}
                onChange={(e) => setName(e.target.value)}
                className="w-full rounded-2xl border border-claude-border bg-white/80 px-4 py-3 text-sm text-claude-ink outline-none transition placeholder:text-claude-muted/70 focus:border-claude-accent/60 focus:ring-4 focus:ring-claude-accent/10"
              />
            </div>
          )}
          <input
            id="auth-email"
            name="email"
            type="email"
            autoComplete="email"
            placeholder="Work email"
            required
            value={email}
            onChange={(e) => setEmail(e.target.value)}
            className="w-full rounded-2xl border border-claude-border bg-white/80 px-4 py-3 text-sm text-claude-ink outline-none transition placeholder:text-claude-muted/70 focus:border-claude-accent/60 focus:ring-4 focus:ring-claude-accent/10"
          />
          <input
            id="auth-password"
            name="password"
            type="password"
            autoComplete={mode === "signup" ? "new-password" : "current-password"}
            placeholder={mode === "signup" ? "Password (min 8 characters)" : "Password"}
            required
            minLength={mode === "signup" ? 8 : 1}
            value={password}
            onChange={(e) => setPassword(e.target.value)}
            className="w-full rounded-2xl border border-claude-border bg-white/80 px-4 py-3 text-sm text-claude-ink outline-none transition placeholder:text-claude-muted/70 focus:border-claude-accent/60 focus:ring-4 focus:ring-claude-accent/10"
          />

          {error && (
            <p className="animate-fade-in rounded-2xl border border-rose-200/80 bg-rose-50/90 px-3.5 py-2.5 text-xs text-rose-700">
              {error}
            </p>
          )}

          <button
            type="submit"
            disabled={loading}
            className="btn-morph mt-1 w-full rounded-2xl bg-claude-ink py-3 text-sm font-medium text-[#fcfbf8] shadow-sm hover:bg-[#32302b] disabled:opacity-50"
          >
            {loading ? "Signing in..." : mode === "signup" ? "Create free workspace" : "Continue"}
          </button>
        </form>

        <p className="mt-6 text-center text-[11px] text-claude-muted/80">
          DuckDB engine · Local-first privacy · Free &amp; open source
        </p>
      </section>
    </main>
  );
}
