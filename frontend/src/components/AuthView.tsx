"use client";

import { useState } from "react";
import { ArrowRight, Eye, EyeOff } from "lucide-react";
import { api } from "@/lib/api";
import type { User } from "@/types";

export default function AuthView({ onAuthenticated }: { onAuthenticated: (user: User) => void }) {
  const [mode, setMode] = useState<"login" | "signup">("login");
  const [name, setName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [showPassword, setShowPassword] = useState(false);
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

  function switchMode(next: "login" | "signup") {
    setMode(next);
    setError("");
  }

  return (
    <main className="grid min-h-screen bg-white lg:grid-cols-2">
      {/* Left architectural brand panel */}
      <section className="relative hidden flex-col justify-between overflow-hidden bg-black p-12 text-white lg:flex">
        <div
          className="pointer-events-none absolute inset-0 opacity-[0.14]"
          style={{
            backgroundImage: "radial-gradient(#ffffff 1px, transparent 1px)",
            backgroundSize: "24px 24px",
          }}
        />

        <div className="relative z-10 flex items-center gap-2.5">
          <div className="grid h-8 w-8 place-items-center rounded-lg bg-white text-sm font-bold text-black">
            E
          </div>
          <span className="text-base font-semibold tracking-tight">EMMA</span>
        </div>

        <div className="relative z-10 max-w-md space-y-6">
          <h1 className="text-4xl font-semibold leading-[1.15] tracking-tight text-white">
            Ask better questions of your data.
          </h1>
          <div className="space-y-3 border-t border-white/15 pt-6 text-sm text-neutral-300">
            <div className="flex items-baseline justify-between gap-4">
              <span className="font-medium text-white">DuckDB SQL Engine</span>
              <span className="text-xs text-neutral-400">Out-of-core · Local-first</span>
            </div>
            <div className="flex items-baseline justify-between gap-4">
              <span className="font-medium text-white">Verified Proof Cards</span>
              <span className="text-xs text-neutral-400">Auditable queries &amp; caveats</span>
            </div>
            <div className="flex items-baseline justify-between gap-4">
              <span className="font-medium text-white">Streaming &amp; Logs</span>
              <span className="text-xs text-neutral-400">Live windows &amp; anomalies</span>
            </div>
          </div>
        </div>

        <div className="relative z-10 text-xs text-neutral-500">
          Free &amp; open-source analytics workbench
        </div>
      </section>

      {/* Right clean auth canvas */}
      <section className="flex items-center justify-center bg-white px-6 py-12 sm:px-12">
        <div className="animate-fade-up w-full max-w-sm">
          {/* Mobile brand mark */}
          <div className="mb-8 flex items-center gap-2.5 lg:hidden">
            <div className="grid h-8 w-8 place-items-center rounded-lg bg-black text-sm font-bold text-white">
              E
            </div>
            <span className="text-base font-semibold tracking-tight text-black">EMMA</span>
          </div>

          <div className="mb-7">
            <h2 className="text-2xl font-semibold tracking-tight text-black">
              {mode === "login" ? "Welcome back" : "Create your workspace"}
            </h2>
            <p className="mt-1.5 text-sm text-neutral-500">
              {mode === "login" ? (
                <>
                  New to EMMA?{" "}
                  <button
                    type="button"
                    onClick={() => switchMode("signup")}
                    className="font-medium text-black underline underline-offset-4 hover:opacity-70"
                  >
                    Create an account
                  </button>
                </>
              ) : (
                <>
                  Already have an account?{" "}
                  <button
                    type="button"
                    onClick={() => switchMode("login")}
                    className="font-medium text-black underline underline-offset-4 hover:opacity-70"
                  >
                    Log in
                  </button>
                </>
              )}
            </p>
          </div>

          <form onSubmit={handleSubmit} className="space-y-4">
            {mode === "signup" && (
              <div className="animate-fade-up space-y-1.5">
                <label htmlFor="auth-name" className="block text-xs font-medium text-neutral-700">
                  Name
                </label>
                <input
                  id="auth-name"
                  name="name"
                  type="text"
                  autoComplete="name"
                  placeholder="Alex Rivera"
                  value={name}
                  onChange={(e) => setName(e.target.value)}
                  className="w-full rounded-xl border border-neutral-200 bg-neutral-50 px-3.5 py-2.5 text-sm text-black outline-none transition placeholder:text-neutral-400 focus:border-black focus:bg-white"
                />
              </div>
            )}

            <div className="space-y-1.5">
              <label htmlFor="auth-email" className="block text-xs font-medium text-neutral-700">
                Email
              </label>
              <input
                id="auth-email"
                name="email"
                type="email"
                autoComplete="email"
                placeholder="you@company.com"
                required
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                className="w-full rounded-xl border border-neutral-200 bg-neutral-50 px-3.5 py-2.5 text-sm text-black outline-none transition placeholder:text-neutral-400 focus:border-black focus:bg-white"
              />
            </div>

            <div className="space-y-1.5">
              <label htmlFor="auth-password" className="block text-xs font-medium text-neutral-700">
                Password
              </label>
              <div className="relative">
                <input
                  id="auth-password"
                  name="password"
                  type={showPassword ? "text" : "password"}
                  autoComplete={mode === "signup" ? "new-password" : "current-password"}
                  placeholder={mode === "signup" ? "At least 8 characters" : "Enter your password"}
                  required
                  minLength={mode === "signup" ? 8 : 1}
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  className="w-full rounded-xl border border-neutral-200 bg-neutral-50 px-3.5 py-2.5 pr-10 text-sm text-black outline-none transition placeholder:text-neutral-400 focus:border-black focus:bg-white"
                />
                <button
                  type="button"
                  onClick={() => setShowPassword((v) => !v)}
                  className="absolute right-2.5 top-1/2 -translate-y-1/2 rounded-md p-1 text-neutral-400 transition hover:text-black"
                  aria-label={showPassword ? "Hide password" : "Show password"}
                >
                  {showPassword ? <EyeOff className="h-4 w-4" /> : <Eye className="h-4 w-4" />}
                </button>
              </div>
            </div>

            {error && (
              <p className="animate-fade-in rounded-xl border border-black/15 bg-neutral-100 px-3.5 py-2.5 text-xs text-black">
                {error}
              </p>
            )}

            <button
              type="submit"
              disabled={loading}
              className="press mt-2 flex w-full items-center justify-center gap-2 rounded-xl bg-black py-2.5 text-sm font-medium text-white hover:bg-neutral-800 disabled:opacity-40"
            >
              <span>{loading ? "Please wait..." : mode === "signup" ? "Create account" : "Continue"}</span>
              {!loading && <ArrowRight className="h-4 w-4" />}
            </button>
          </form>
        </div>
      </section>
    </main>
  );
}
