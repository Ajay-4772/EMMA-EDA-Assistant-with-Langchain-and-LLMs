"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import { ArrowLeft, Check, CheckCircle2, Eye, EyeOff, LogOut, RefreshCw, ShieldAlert, Trash2 } from "lucide-react";
import EmmaLogo from "@/components/EmmaLogo";
import SessionTimeoutGuard from "@/components/SessionTimeoutGuard";
import ThemeToggle from "@/components/ThemeToggle";
import { api } from "@/lib/api";

type AdminTab = "overview" | "users" | "audit" | "storage";

type OverviewData = Awaited<ReturnType<typeof api.adminOverview>>;
type AdminUser = Awaited<ReturnType<typeof api.adminUsers>>["users"][number];
type AuditEntry = Awaited<ReturnType<typeof api.adminAuditLogs>>["logs"][number];

export default function AdminDashboardPage() {
  const [tab, setTab] = useState<AdminTab>("overview");
  const [overview, setOverview] = useState<OverviewData | null>(null);
  const [users, setUsers] = useState<AdminUser[]>([]);
  const [logs, setLogs] = useState<AuditEntry[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [needsLogin, setNeedsLogin] = useState(false);
  const [loginEmail, setLoginEmail] = useState("");
  const [loginPassword, setLoginPassword] = useState("");
  const [showLoginPassword, setShowLoginPassword] = useState(false);
  const [needsUnlock, setNeedsUnlock] = useState(false);
  const [unlockPassword, setUnlockPassword] = useState("");
  const [showUnlockPassword, setShowUnlockPassword] = useState(false);
  const [shakeKey, setShakeKey] = useState(0);
  const [loginStatus, setLoginStatus] = useState<"idle" | "loading" | "success">("idle");
  const [busyId, setBusyId] = useState<string | null>(null);

  async function loadAll() {
    setLoading(true);
    setError("");
    try {
      const [ov, us, al] = await Promise.all([
        api.adminOverview(),
        api.adminUsers(),
        api.adminAuditLogs(50),
      ]);
      setNeedsLogin(false);
      setNeedsUnlock(false);
      setOverview(ov);
      setUsers(us.users);
      setLogs(al.logs);
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Access denied.";
      const lower = msg.toLowerCase();
      if (lower.includes("authentication required") || lower.includes("invalid or expired")) {
        setNeedsLogin(true);
        setNeedsUnlock(false);
        setError("");
      } else if (lower.includes("unlock required")) {
        setNeedsLogin(false);
        setNeedsUnlock(true);
        setError("");
      } else {
        setError(msg);
      }
    } finally {
      setLoading(false);
    }
  }

  async function handleAdminLogin(e: React.FormEvent) {
    e.preventDefault();
    setError("");
    setLoginStatus("loading");
    try {
      await api.adminLogin(loginEmail.trim(), loginPassword);
      setLoginPassword("");
      setLoginStatus("success");
      setTimeout(async () => {
        setLoginStatus("idle");
        await loadAll();
      }, 500);
    } catch (err) {
      setLoginStatus("idle");
      setError(err instanceof Error ? err.message : "Invalid email or password.");
      setShakeKey((k) => k + 1);
    }
  }

  async function handleAdminLogout() {
    await api.adminLogout();
    setOverview(null);
    setUsers([]);
    setLogs([]);
    setNeedsLogin(true);
    setNeedsUnlock(false);
    setError("");
  }

  async function handleUnlock(e: React.FormEvent) {
    e.preventDefault();
    setError("");
    try {
      await api.adminUnlock(unlockPassword);
      setUnlockPassword("");
      setNeedsUnlock(false);
      await loadAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Invalid admin password.");
    }
  }

  useEffect(() => {
    loadAll();
  }, []);

  async function toggleRole(user: AdminUser) {
    setBusyId(user.id);
    setError("");
    try {
      const next = user.role === "ADMIN" ? "USER" : "ADMIN";
      await api.adminUpdateRole(user.id, next);
      await loadAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to update role.");
    } finally {
      setBusyId(null);
    }
  }

  async function removeUser(user: AdminUser) {
    setBusyId(user.id);
    setError("");
    try {
      await api.adminDeleteUser(user.id);
      await loadAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to delete user.");
    } finally {
      setBusyId(null);
    }
  }

  if (loading && !overview) {
    return (
      <main className="flex min-h-screen items-center justify-center bg-white text-sm text-neutral-500">
        Loading admin panel...
      </main>
    );
  }

  if (needsLogin && !overview) {
    return (
      <main className="flex min-h-screen items-center justify-center bg-white p-6">
        <form
          key={shakeKey}
          onSubmit={handleAdminLogin}
          className={`w-full max-w-[340px] space-y-4 rounded-2xl border border-neutral-200 bg-white p-6 shadow-[0_2px_12px_rgba(0,0,0,0.04)] ${
            shakeKey > 0 ? "animate-shake" : "animate-fade-up"
          }`}
        >
          <div className="text-center">
            <EmmaLogo size={34} className="mx-auto mb-3" />
            <h1 className="text-lg font-semibold tracking-tight text-black">EMMA Admin Portal</h1>
            <p className="mt-1 text-xs text-neutral-500">Sign in with your administrator credentials</p>
          </div>
          <div className="space-y-1">
            <label htmlFor="admin-email" className="block text-xs font-medium text-black">
              Email
            </label>
            <input
              id="admin-email"
              name="email"
              type="email"
              required
              autoComplete="email"
              placeholder="admin@company.com"
              value={loginEmail}
              onChange={(e) => setLoginEmail(e.target.value)}
              className="w-full rounded-lg border border-neutral-200 px-3 py-2 text-xs text-black outline-none focus:border-black"
            />
          </div>
          <div className="space-y-1">
            <label htmlFor="admin-password" className="block text-xs font-medium text-black">
              Password
            </label>
            <div className="relative">
              <input
                id="admin-password"
                name="password"
                type={showLoginPassword ? "text" : "password"}
                required
                autoComplete="current-password"
                placeholder="Password"
                value={loginPassword}
                onChange={(e) => setLoginPassword(e.target.value)}
                className="w-full rounded-lg border border-neutral-200 px-3 py-2 pr-9 text-xs text-black outline-none focus:border-black"
              />
              <button
                type="button"
                onClick={() => setShowLoginPassword((v) => !v)}
                className="absolute right-2 top-1/2 -translate-y-1/2 rounded p-0.5 text-neutral-400 transition hover:text-black"
                aria-label={showLoginPassword ? "Hide password" : "Show password"}
              >
                {showLoginPassword ? <EyeOff className="h-3.5 w-3.5" /> : <Eye className="h-3.5 w-3.5" />}
              </button>
            </div>
          </div>
          {error && <p className="rounded-lg border border-red-200 bg-red-50 px-3 py-2 text-[11px] text-red-700">{error}</p>}
          <button
            type="submit"
            disabled={loginStatus !== "idle"}
            className={`press flex w-full items-center justify-center gap-1.5 rounded-lg py-2 text-xs font-medium text-white transition-colors ${
              loginStatus === "success" ? "bg-emerald-600" : "bg-black hover:bg-neutral-800"
            } disabled:opacity-75`}
          >
            {loginStatus === "success" && <Check className="h-3.5 w-3.5" />}
            <span>
              {loginStatus === "loading"
                ? "Signing in..."
                : loginStatus === "success"
                  ? "Signed in"
                  : "Sign in to Admin Portal"}
            </span>
          </button>
        </form>
      </main>
    );
  }

  if (needsUnlock && !overview) {
    return (
      <main className="flex min-h-screen items-center justify-center bg-white p-6">
        <form
          onSubmit={handleUnlock}
          className="animate-fade-up w-full max-w-[340px] space-y-4 rounded-2xl border border-neutral-200 bg-white p-6 shadow-sm"
        >
          <div className="text-center">
            <EmmaLogo size={34} className="mx-auto mb-3" />
            <h1 className="text-lg font-semibold text-black">Admin Unlock</h1>
            <p className="mt-1 text-xs text-neutral-500">Enter your dedicated admin panel password.</p>
          </div>
          <div className="relative">
            <input
              type={showUnlockPassword ? "text" : "password"}
              required
              placeholder="Admin password"
              value={unlockPassword}
              onChange={(e) => setUnlockPassword(e.target.value)}
              className="w-full rounded-lg border border-neutral-200 px-3 py-2 pr-9 text-xs text-black outline-none focus:border-black"
            />
            <button
              type="button"
              onClick={() => setShowUnlockPassword((v) => !v)}
              className="absolute right-2 top-1/2 -translate-y-1/2 rounded p-0.5 text-neutral-400 transition hover:text-black"
              aria-label={showUnlockPassword ? "Hide password" : "Show password"}
            >
              {showUnlockPassword ? <EyeOff className="h-3.5 w-3.5" /> : <Eye className="h-3.5 w-3.5" />}
            </button>
          </div>
          {error && <p className="rounded-lg bg-neutral-100 px-3 py-2 text-[11px] text-black">{error}</p>}
          <button
            type="submit"
            className="press w-full rounded-lg bg-black py-2 text-xs font-medium text-white hover:bg-neutral-800"
          >
            Unlock Admin Panel
          </button>
        </form>
      </main>
    );
  }

  if (error && !overview) {
    return (
      <main className="flex min-h-screen items-center justify-center bg-white p-6">
        <div className="max-w-md rounded-2xl border border-neutral-200 bg-white p-8 text-center">
          <ShieldAlert className="mx-auto mb-3 h-7 w-7 text-black" />
          <h1 className="text-lg font-semibold text-black">Admin access required</h1>
          <p className="mt-2 text-xs leading-relaxed text-neutral-500">{error}</p>
          <p className="mt-2 font-mono text-[11px] text-neutral-400">
            Set ADMIN_EMAILS=your@email.com in .env and sign in.
          </p>
          <Link
            href="/"
            className="press mt-5 inline-flex items-center gap-1.5 rounded-lg bg-black px-4 py-2 text-xs font-medium text-white hover:bg-neutral-800"
          >
            <ArrowLeft className="h-3.5 w-3.5" /> Back to EMMA
          </Link>
        </div>
      </main>
    );
  }

  const cacheTotal = (overview?.query_cache.hits ?? 0) + (overview?.query_cache.misses ?? 0);
  const cacheHitRate = cacheTotal > 0 ? Math.round(((overview?.query_cache.hits ?? 0) / cacheTotal) * 100) : 0;

  return (
    <div className="min-h-screen bg-white text-black">
      <header className="sticky top-0 z-20 flex h-14 items-center justify-between border-b border-neutral-200 bg-white px-6">
        <div className="flex items-center gap-4">
          <Link href="/" className="inline-flex items-center gap-2 text-sm font-semibold text-black">
            <EmmaLogo size={28} />
            EMMA Admin
          </Link>
          <nav className="flex items-center gap-1 text-xs">
            {(["overview", "users", "audit", "storage"] as AdminTab[]).map((id) => (
              <button
                key={id}
                type="button"
                onClick={() => setTab(id)}
                className={`rounded-md px-3 py-1.5 font-medium capitalize transition ${
                  tab === id ? "bg-black text-white" : "text-neutral-600 hover:bg-neutral-100 hover:text-black"
                }`}
              >
                {id}
              </button>
            ))}
          </nav>
        </div>

        <div className="flex items-center gap-3 text-xs">
          <span className="hidden text-neutral-500 sm:inline">{overview?.viewer.email}</span>
          <ThemeToggle variant="icon" />
          <button
            type="button"
            onClick={loadAll}
            className="press inline-flex items-center gap-1.5 rounded-lg border border-neutral-200 px-3 py-1.5 font-medium text-neutral-800 hover:border-black"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} /> Refresh
          </button>
          <button
            type="button"
            onClick={handleAdminLogout}
            className="press inline-flex items-center gap-1.5 rounded-lg bg-red-600 px-3 py-1.5 font-medium text-white hover:bg-red-700"
          >
            <LogOut className="h-3.5 w-3.5" /> Logout
          </button>
        </div>
      </header>

      <main className="mx-auto max-w-6xl space-y-6 px-6 py-8">
        {error && (
          <div className="rounded-lg border border-neutral-300 bg-neutral-100 px-4 py-2 text-xs text-black">
            {error}
          </div>
        )}

        {tab === "overview" && overview && (
          <div className="animate-fade-in space-y-6">
            <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
              <Kpi label="Users" value={overview.counts.users} />
              <Kpi label="Workspaces" value={overview.counts.workspaces} />
              <Kpi label="Datasets" value={overview.counts.datasets} />
              <Kpi label="Chats" value={overview.counts.chats} />
              <Kpi label="Messages" value={overview.counts.messages} />
              <Kpi label="Live Streams" value={overview.counts.streams} />
              <Kpi label="Total Requests" value={overview.telemetry.requests_total} />
              <Kpi label="Avg / p95 ms" value={`${overview.telemetry.latency_avg_ms} / ${overview.telemetry.latency_p95_ms}`} />
            </div>

            <div className="grid gap-4 lg:grid-cols-2">
              <section className="rounded-xl border border-neutral-200 bg-white p-5">
                <h2 className="text-sm font-semibold text-black">System Health &amp; Cache</h2>
                <div className="mt-4 space-y-2.5 text-xs">
                  <Row label="Uptime" value={`${overview.telemetry.uptime_seconds}s`} />
                  <Row label="5xx Errors" value={String(overview.telemetry.errors_5xx)} />
                  <Row label="Status Buckets" value={JSON.stringify(overview.telemetry.status_buckets)} />
                  <Row label="Query Cache Entries" value={String(overview.query_cache.entries)} />
                  <Row label="Query Cache Hit Rate" value={`${cacheHitRate}% (${overview.query_cache.hits}/${cacheTotal})`} />
                  <Row
                    label="Audit Hash Chain"
                    value={
                      overview.audit_chain.valid
                        ? `Valid (${overview.audit_chain.checked} entries)`
                        : `Broken at #${overview.audit_chain.broken_at_id}`
                    }
                  />
                </div>
              </section>

              <section className="rounded-xl border border-neutral-200 bg-white p-5">
                <h2 className="text-sm font-semibold text-black">LLM Providers ($0 Router)</h2>
                <div className="mt-4 space-y-2.5 text-xs">
                  {overview.llm_providers.map((p) => (
                    <div key={p.id} className="flex items-center justify-between rounded-lg border border-neutral-100 px-3 py-2">
                      <div>
                        <div className="font-medium text-black">{p.name}</div>
                        <div className="font-mono text-[11px] text-neutral-500">{p.model}</div>
                      </div>
                      <span
                        className={`rounded-full px-2 py-0.5 text-[10px] font-medium ${
                          p.configured ? "bg-black text-white" : "bg-neutral-100 text-neutral-500"
                        }`}
                      >
                        {p.configured ? "Connected" : "Not connected"}
                      </span>
                    </div>
                  ))}
                </div>
              </section>
            </div>
          </div>
        )}

        {tab === "users" && (
          <section className="animate-fade-in overflow-hidden rounded-xl border border-neutral-200 bg-white">
            <div className="border-b border-neutral-100 px-5 py-3 text-sm font-semibold text-black">
              Users ({users.length})
            </div>
            <div className="overflow-x-auto">
              <table className="min-w-full divide-y divide-neutral-200 text-xs">
                <thead className="bg-neutral-50 text-left text-neutral-600">
                  <tr>
                    <th className="px-4 py-2.5 font-medium">Name</th>
                    <th className="px-4 py-2.5 font-medium">Email</th>
                    <th className="px-4 py-2.5 font-medium">Role</th>
                    <th className="px-4 py-2.5 font-medium">Datasets</th>
                    <th className="px-4 py-2.5 font-medium">Chats</th>
                    <th className="px-4 py-2.5 font-medium text-right">Actions</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-neutral-100">
                  {users.map((u) => {
                    const isSelf = overview?.viewer.id === u.id;
                    return (
                      <tr key={u.id} className="hover:bg-neutral-50">
                        <td className="px-4 py-2.5 font-medium text-black">{u.name}</td>
                        <td className="px-4 py-2.5 text-neutral-600">{u.email}</td>
                        <td className="px-4 py-2.5">
                          <span
                            className={`rounded-full px-2 py-0.5 text-[10px] font-medium ${
                              u.role === "ADMIN" ? "bg-black text-white" : "bg-neutral-100 text-neutral-700"
                            }`}
                          >
                            {u.role}
                          </span>
                        </td>
                        <td className="px-4 py-2.5 text-neutral-600">{u.datasets}</td>
                        <td className="px-4 py-2.5 text-neutral-600">{u.chats}</td>
                        <td className="px-4 py-2.5 text-right">
                          <div className="inline-flex items-center gap-2">
                            <button
                              type="button"
                              disabled={busyId === u.id || isSelf}
                              onClick={() => toggleRole(u)}
                              className="rounded-md border border-neutral-200 px-2.5 py-1 text-[11px] font-medium text-black hover:border-black disabled:opacity-40"
                            >
                              {u.role === "ADMIN" ? "Make User" : "Make Admin"}
                            </button>
                            <button
                              type="button"
                              disabled={busyId === u.id || isSelf}
                              onClick={() => removeUser(u)}
                              className="rounded-md p-1 text-neutral-400 hover:text-black disabled:opacity-30"
                              title="Delete user"
                            >
                              <Trash2 className="h-3.5 w-3.5" />
                            </button>
                          </div>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </section>
        )}

        {tab === "audit" && (
          <section className="animate-fade-in overflow-hidden rounded-xl border border-neutral-200 bg-white">
            <div className="flex items-center justify-between border-b border-neutral-100 px-5 py-3">
              <span className="text-sm font-semibold text-black">Audit Log (Append-Only SHA-256 Chain)</span>
              {overview?.audit_chain.valid && (
                <span className="inline-flex items-center gap-1 text-xs text-black">
                  <CheckCircle2 className="h-3.5 w-3.5" /> Verified
                </span>
              )}
            </div>
            <div className="overflow-x-auto">
              <table className="min-w-full divide-y divide-neutral-200 text-xs">
                <thead className="bg-neutral-50 text-left text-neutral-600">
                  <tr>
                    <th className="px-4 py-2.5 font-medium">#</th>
                    <th className="px-4 py-2.5 font-medium">Action</th>
                    <th className="px-4 py-2.5 font-medium">Target</th>
                    <th className="px-4 py-2.5 font-medium">Hash</th>
                    <th className="px-4 py-2.5 font-medium">Timestamp</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-neutral-100 font-mono">
                  {logs.map((l) => (
                    <tr key={l.id} className="hover:bg-neutral-50">
                      <td className="px-4 py-2 text-neutral-500">{l.id}</td>
                      <td className="px-4 py-2 font-medium text-black">{l.action}</td>
                      <td className="px-4 py-2 text-neutral-600">{l.target_type}:{l.target_id.slice(0, 8)}</td>
                      <td className="px-4 py-2 text-neutral-500">{l.entry_hash}…</td>
                      <td className="px-4 py-2 text-neutral-500">{l.created_at.slice(0, 19).replace("T", " ")}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        )}

        {tab === "storage" && overview && (
          <section className="animate-fade-in space-y-5">
            <div className="grid grid-cols-2 gap-3 sm:grid-cols-3">
              <Kpi
                label="Connected Cloud Storage"
                value={overview.storage.pooled_free_gb > 0 ? `${overview.storage.pooled_free_gb} GB` : "Local only"}
              />
              <Kpi
                label="Parquet Est. Capacity"
                value={
                  overview.storage.estimated_csv_equivalent_gb > 0
                    ? `~${overview.storage.estimated_csv_equivalent_gb} GB`
                    : "Local disk"
                }
              />
              <Kpi label="Active Default" value={overview.storage.active_default} />
            </div>

            <div>
              <h3 className="mb-2.5 text-xs font-semibold uppercase tracking-wider text-neutral-400">
                Storage Providers
              </h3>
              <div className="grid gap-3 sm:grid-cols-2">
                {overview.storage.providers.map((p) => (
                  <div key={p.id} className="rounded-xl border border-neutral-200 bg-white p-4 text-xs">
                    <div className="flex items-center justify-between">
                      <span className="text-sm font-medium text-black">{p.name}</span>
                      <span
                        className={`rounded-full px-2 py-0.5 text-[10px] font-medium ${
                          p.status === "connected" ? "bg-black text-white" : "bg-neutral-100 text-neutral-500"
                        }`}
                      >
                        {p.status === "connected" ? "Connected" : "Not connected"}
                      </span>
                    </div>
                    <div className="mt-1 text-neutral-500">
                      {p.free_gb > 0 ? `${p.free_gb} GB free tier` : "Local disk"} · {p.egress_cost}
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </section>
        )}
      </main>
      <SessionTimeoutGuard
        active={Boolean(overview)}
        timeoutMinutes={15}
        warningMinutes={2}
        label="admin session"
        onTimeout={handleAdminLogout}
      />
    </div>
  );
}

function Kpi({ label, value }: { label: string; value: string | number }) {
  return (
    <div className="rounded-xl border border-neutral-200 bg-white p-4">
      <div className="text-[11px] text-neutral-500">{label}</div>
      <div className="mt-1 text-xl font-semibold text-black">{value}</div>
    </div>
  );
}

function Row({ label, value }: { label: string; value: string }) {
  return (
    <div className="flex items-center justify-between border-b border-neutral-100 pb-2 last:border-0 last:pb-0">
      <span className="text-neutral-500">{label}</span>
      <span className="font-mono font-medium text-black">{value}</span>
    </div>
  );
}
