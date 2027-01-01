"use client";

import { useState } from "react";
import { ArrowRight, Eye, EyeOff, Lock, Mail, User as UserIcon } from "lucide-react";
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

  const pwStrength =
    password.length === 0
      ? 0
      : password.length < 8
        ? 1
        : /[A-Z]/.test(password) && /\d/.test(password) && /[^A-Za-z0-9]/.test(password)
          ? 3
          : 2;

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
    <main className="relative flex min-h-screen flex-col items-center justify-center overflow-hidden bg-[#fafafa] px-4 py-10">
      {/* Subtle fading grid background */}
      <div
        className="pointer-events-none absolute inset-0 opacity-[0.45]"
        style={{
          backgroundImage:
            "linear-gradient(to right, #e5e5e5 1px, transparent 1px), linear-gradient(to bottom, #e5e5e5 1px, transparent 1px)",
          backgroundSize: "40px 40px",
          maskImage: "radial-gradient(ellipse 65% 60% at 50% 45%, #000 35%, transparent 100%)",
          WebkitMaskImage: "radial-gradient(ellipse 65% 60% at 50% 45%, #000 35%, transparent 100%)",
        }}
      />

      {/* Centered modern auth card */}
      <section className="animate-fade-up relative z-10 w-full max-w-[420px] rounded-[24px] border border-neutral-200/90 bg-white p-8 shadow-[0_20px_60px_rgba(0,0,0,0.06)]">
        {/* Brand header */}
        <div className="mb-6 flex items-center justify-center gap-2.5">
          <div className="grid h-8 w-8 place-items-center rounded-lg bg-black text-sm font-bold text-white">
            E
          </div>
          <span className="text-base font-semibold tracking-tight text-black">EMMA</span>
        </div>

        <h1 className="text-center text-2xl font-semibold tracking-tight text-black">
          {mode === "login" ? "Sign in" : "Create account"}
        </h1>
        <p className="mt-1 text-center text-sm text-neutral-500">
          {mode === "login"
            ? "Access your analytics workspace."
            : "Start analyzing data with DuckDB and AI."}
        </p>

        {/* Sliding underline tabs */}
        <div className="relative mt-6 grid grid-cols-2 border-b border-neutral-200 text-sm">
          <div
            className="pointer-events-none absolute bottom-[-1px] h-[2px] w-1/2 bg-black transition-transform duration-200 ease-[cubic-bezier(0.22,1,0.36,1)]"
            style={{ transform: mode === "login" ? "translateX(0%)" : "translateX(100%)" }}
          />
          <button
            type="button"
            onClick={() => switchMode("login")}
            className={`pb-2.5 font-medium transition-colors ${
              mode === "login" ? "text-black" : "text-neutral-400 hover:text-neutral-700"
            }`}
          >
            Sign in
          </button>
          <button
            type="button"
            onClick={() => switchMode("signup")}
            className={`pb-2.5 font-medium transition-colors ${
              mode === "signup" ? "text-black" : "text-neutral-400 hover:text-neutral-700"
            }`}
          >
            Sign up
          </button>
        </div>

        <form onSubmit={handleSubmit} className="mt-6 space-y-4">
          {mode === "signup" && (
            <div className="animate-fade-up space-y-1.5">
              <label htmlFor="auth-name" className="block text-xs font-medium text-neutral-700">
                Full name
              </label>
              <div className="relative">
                <UserIcon className="pointer-events-none absolute left-3.5 top-1/2 h-4 w-4 -translate-y-1/2 text-neutral-400" />
                <input
                  id="auth-name"
                  name="name"
                  type="text"
                  autoComplete="name"
                  placeholder="Alex Rivera"
                  value={name}
                  onChange={(e) => setName(e.target.value)}
                  className="w-full rounded-xl border border-neutral-200 bg-white py-2.5 pl-10 pr-3.5 text-sm text-black outline-none transition placeholder:text-neutral-400 focus:border-black focus:ring-2 focus:ring-black/5"
                />
              </div>
            </div>
          )}

          <div className="space-y-1.5">
            <label htmlFor="auth-email" className="block text-xs font-medium text-neutral-700">
              Email address
            </label>
            <div className="relative">
              <Mail className="pointer-events-none absolute left-3.5 top-1/2 h-4 w-4 -translate-y-1/2 text-neutral-400" />
              <input
                id="auth-email"
                name="email"
                type="email"
                autoComplete="email"
                placeholder="you@company.com"
                required
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                className="w-full rounded-xl border border-neutral-200 bg-white py-2.5 pl-10 pr-3.5 text-sm text-black outline-none transition placeholder:text-neutral-400 focus:border-black focus:ring-2 focus:ring-black/5"
              />
            </div>
          </div>

          <div className="space-y-1.5">
            <label htmlFor="auth-password" className="block text-xs font-medium text-neutral-700">
              Password
            </label>
            <div className="relative">
              <Lock className="pointer-events-none absolute left-3.5 top-1/2 h-4 w-4 -translate-y-1/2 text-neutral-400" />
              <input
                id="auth-password"
                name="password"
                type={showPassword ? "text" : "password"}
                autoComplete={mode === "signup" ? "new-password" : "current-password"}
                placeholder={mode === "signup" ? "Minimum 8 characters" : "Enter your password"}
                required
                minLength={mode === "signup" ? 8 : 1}
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                className="w-full rounded-xl border border-neutral-200 bg-white py-2.5 pl-10 pr-10 text-sm text-black outline-none transition placeholder:text-neutral-400 focus:border-black focus:ring-2 focus:ring-black/5"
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

            {mode === "signup" && password.length > 0 && (
              <div className="flex items-center gap-1.5 pt-1">
                {[1, 2, 3].map((step) => (
                  <div
                    key={step}
                    className={`h-1 flex-1 rounded-full transition-colors duration-200 ${
                      pwStrength >= step ? "bg-black" : "bg-neutral-200"
                    }`}
                  />
                ))}
                <span className="pl-1 text-[11px] text-neutral-500">
                  {pwStrength === 1 ? "Weak" : pwStrength === 2 ? "Good" : "Strong"}
                </span>
              </div>
            )}
          </div>

          {error && (
            <p className="animate-fade-in rounded-xl border border-neutral-300 bg-neutral-100 px-3.5 py-2.5 text-xs text-black">
              {error}
            </p>
          )}

          <button
            type="submit"
            disabled={loading}
            className="press mt-2 flex w-full items-center justify-center gap-2 rounded-xl bg-black py-2.5 text-sm font-medium text-white shadow-sm hover:bg-neutral-800 disabled:opacity-40"
          >
            <span>{loading ? "Please wait..." : mode === "signup" ? "Create account" : "Sign in"}</span>
            {!loading && <ArrowRight className="h-4 w-4" />}
          </button>
        </form>
      </section>

      <p className="relative z-10 mt-6 text-xs text-neutral-400">
        HttpOnly sessions · Local-first DuckDB · Open source
      </p>
    </main>
  );
}
