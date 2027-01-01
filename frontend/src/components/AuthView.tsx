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
    <main className="flex min-h-screen items-center justify-center bg-white p-6">
      <section className="w-full max-w-sm">
        <div className="mb-8 text-center">
          <h1 className="text-2xl font-semibold tracking-tight text-black">EMMA</h1>
          <p className="mt-1.5 text-sm text-neutral-500">
            {mode === "login" ? "Sign in to your workspace" : "Create your free workspace"}
          </p>
        </div>

        <div className="mb-5 grid grid-cols-2 rounded-lg border border-neutral-200 bg-neutral-100 p-0.5 text-sm">
          <button
            type="button"
            onClick={() => {
              setMode("login");
              setError("");
            }}
            className={`rounded-md py-1.5 font-medium transition ${
              mode === "login" ? "bg-white text-black shadow-sm" : "text-neutral-500 hover:text-black"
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
            className={`rounded-md py-1.5 font-medium transition ${
              mode === "signup" ? "bg-white text-black shadow-sm" : "text-neutral-500 hover:text-black"
            }`}
          >
            Sign up
          </button>
        </div>

        <form onSubmit={handleSubmit} className="space-y-3">
          {mode === "signup" && (
            <input
              id="auth-name"
              name="name"
              type="text"
              autoComplete="name"
              placeholder="Name"
              value={name}
              onChange={(e) => setName(e.target.value)}
              className="w-full rounded-lg border border-neutral-300 bg-white px-3.5 py-2.5 text-sm text-black outline-none placeholder:text-neutral-400 focus:border-black"
            />
          )}
          <input
            id="auth-email"
            name="email"
            type="email"
            autoComplete="email"
            placeholder="Email"
            required
            value={email}
            onChange={(e) => setEmail(e.target.value)}
            className="w-full rounded-lg border border-neutral-300 bg-white px-3.5 py-2.5 text-sm text-black outline-none placeholder:text-neutral-400 focus:border-black"
          />
          <input
            id="auth-password"
            name="password"
            type="password"
            autoComplete={mode === "signup" ? "new-password" : "current-password"}
            placeholder={mode === "signup" ? "Password (min 8 chars)" : "Password"}
            required
            minLength={mode === "signup" ? 8 : 1}
            value={password}
            onChange={(e) => setPassword(e.target.value)}
            className="w-full rounded-lg border border-neutral-300 bg-white px-3.5 py-2.5 text-sm text-black outline-none placeholder:text-neutral-400 focus:border-black"
          />

          {error && <p className="rounded-lg border border-neutral-300 bg-neutral-100 px-3 py-2 text-xs text-black">{error}</p>}

          <button
            type="submit"
            disabled={loading}
            className="w-full rounded-lg bg-black py-2.5 text-sm font-medium text-white transition hover:bg-neutral-800 disabled:opacity-40"
          >
            {loading ? "Please wait..." : mode === "signup" ? "Create account" : "Continue"}
          </button>
        </form>
      </section>
    </main>
  );
}
