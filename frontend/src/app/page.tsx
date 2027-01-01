"use client";

import { useEffect, useRef, useState } from "react";
import { Activity, Building2, Database, LogOut, MessageSquare, Plus, Trash2, Upload } from "lucide-react";
import AuthView from "@/components/AuthView";
import ChatWorkbench from "@/components/ChatWorkbench";
import ContextModal from "@/components/ContextModal";
import DataExplorer from "@/components/DataExplorer";
import StreamMonitor from "@/components/StreamMonitor";
import { api } from "@/lib/api";
import type { ChatMessage, ChatSummary, ConnectorInfo, Dataset, StreamSource, User, Workspace } from "@/types";

type Tab = "chat" | "data" | "streams";

const TABS: { id: Tab; label: string; icon: React.ReactNode }[] = [
  { id: "chat", label: "Chat", icon: <MessageSquare className="h-3.5 w-3.5" /> },
  { id: "data", label: "Explorer", icon: <Database className="h-3.5 w-3.5" /> },
  { id: "streams", label: "Streams", icon: <Activity className="h-3.5 w-3.5" /> },
];

export default function HomePage() {
  const [user, setUser] = useState<User | null>(null);
  const [checking, setChecking] = useState(true);
  const [workspace, setWorkspace] = useState<Workspace | null>(null);
  const [datasets, setDatasets] = useState<Dataset[]>([]);
  const [activeDataset, setActiveDataset] = useState<Dataset | null>(null);
  const [connectors, setConnectors] = useState<ConnectorInfo[]>([]);
  const [streams, setStreams] = useState<StreamSource[]>([]);
  const [chats, setChats] = useState<ChatSummary[]>([]);
  const [activeChatId, setActiveChatId] = useState<string | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [mode, setMode] = useState<"analyst" | "executive">("analyst");
  const [tab, setTab] = useState<Tab>("chat");
  const [showContext, setShowContext] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [sending, setSending] = useState(false);
  const [bannerError, setBannerError] = useState("");
  const fileRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    api
      .me()
      .then((u) => setUser(u))
      .catch(() => setUser(null))
      .finally(() => setChecking(false));
  }, []);

  useEffect(() => {
    if (!user) return;
    loadWorkspaceData();
  }, [user]);

  async function loadWorkspaceData() {
    try {
      const [{ workspaces }, { connectors: connList }] = await Promise.all([api.listWorkspaces(), api.listConnectors()]);
      setConnectors(connList);
      const ws = workspaces[0] || null;
      setWorkspace(ws);
      if (!ws) return;
      const [dsRes, stRes, chRes] = await Promise.all([
        api.listDatasets(ws.id),
        api.listStreams(ws.id),
        api.listChats(ws.id),
      ]);
      setDatasets(dsRes.datasets);
      setStreams(stRes.streams);
      setChats(chRes.chats);
    } catch (err) {
      setBannerError(err instanceof Error ? err.message : "Failed to load workspace.");
    }
  }

  async function selectDataset(ds: Dataset) {
    setBannerError("");
    try {
      const full = await api.getDataset(ds.id);
      setActiveDataset(full);
    } catch (err) {
      setBannerError(err instanceof Error ? err.message : "Failed to load dataset.");
    }
  }

  async function handleUpload(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    if (!file || !workspace) return;
    setUploading(true);
    setBannerError("");
    try {
      const uploaded = await api.uploadDataset(workspace.id, file);
      setDatasets((prev) => [uploaded, ...prev]);
      setActiveDataset(uploaded);
      setTab("data");
    } catch (err) {
      setBannerError(err instanceof Error ? err.message : "Upload failed.");
    } finally {
      setUploading(false);
      if (fileRef.current) fileRef.current.value = "";
    }
  }

  async function selectChat(chatId: string) {
    setBannerError("");
    try {
      const res = await api.getChat(chatId);
      setActiveChatId(chatId);
      setMessages(res.messages);
      if (res.chat.dataset_id) {
        const ds = await api.getDataset(res.chat.dataset_id);
        setActiveDataset(ds);
      }
      setTab("chat");
    } catch (err) {
      setBannerError(err instanceof Error ? err.message : "Failed to load chat.");
    }
  }

  async function startNewChat() {
    setActiveChatId(null);
    setMessages([]);
    setTab("chat");
  }

  async function handleSend(text: string) {
    if (!workspace) return;
    setSending(true);
    setBannerError("");
    try {
      let chatId = activeChatId;
      if (!chatId) {
        const created = await api.createChat(workspace.id, activeDataset?.id ?? null, text.slice(0, 72));
        chatId = created.id;
        setActiveChatId(chatId);
        setChats((prev) => [created, ...prev]);
      }
      const res = await api.sendMessage(chatId, text, mode, activeDataset?.id ?? null);
      setMessages((prev) => [...prev, res.user_message, res.assistant_message]);
    } catch (err) {
      setBannerError(err instanceof Error ? err.message : "Analysis failed.");
    } finally {
      setSending(false);
    }
  }

  async function handleDeleteChat(chatId: string) {
    setBannerError("");
    try {
      await api.deleteChat(chatId);
      setChats((prev) => prev.filter((c) => c.id !== chatId));
      if (activeChatId === chatId) {
        setActiveChatId(null);
        setMessages([]);
      }
    } catch (err) {
      setBannerError(err instanceof Error ? err.message : "Failed to delete chat.");
    }
  }

  async function handleInvestigateAnomaly(prompt: string) {
    setActiveChatId(null);
    setMessages([]);
    setTab("chat");
    await handleSend(prompt);
  }

  async function handleLogout() {
    await api.logout();
    setUser(null);
    setWorkspace(null);
    setDatasets([]);
    setActiveDataset(null);
    setChats([]);
    setMessages([]);
    setActiveChatId(null);
  }

  if (checking) {
    return (
      <main className="ambient-canvas flex min-h-screen items-center justify-center gap-3 text-sm text-claude-muted">
        <span className="h-2.5 w-2.5 animate-liquid-pulse rounded-full bg-claude-accent" />
        <span className="font-serif text-base">Opening EMMA…</span>
      </main>
    );
  }

  if (!user) {
    return <AuthView onAuthenticated={setUser} />;
  }

  const activeTabIndex = TABS.findIndex((t) => t.id === tab);

  return (
    <div className="ambient-canvas relative flex h-screen gap-3 overflow-hidden p-3">
      {/* Ambient morphing liquid blobs */}
      <div className="pointer-events-none fixed -left-24 top-12 h-80 w-80 animate-orb-drift bg-[#d97757]/10 blur-3xl" />
      <div className="pointer-events-none fixed -bottom-24 right-8 h-96 w-96 animate-orb-drift-slow bg-[#a4b5a5]/14 blur-3xl" />

      {/* Liquid glass sidebar */}
      <aside className="glass-panel relative z-10 flex w-[272px] shrink-0 flex-col overflow-hidden rounded-[28px]">
        <div className="flex items-center justify-between border-b border-claude-border/60 px-4 py-4">
          <div className="flex min-w-0 items-center gap-2.5">
            <div className="grid h-9 w-9 shrink-0 place-items-center rounded-2xl bg-claude-accent font-serif text-base font-semibold text-white shadow-sm shadow-claude-accent/25">
              E
            </div>
            <div className="min-w-0">
              <div className="truncate font-serif text-base font-medium leading-tight text-claude-ink">EMMA</div>
              <div className="truncate text-[11px] text-claude-muted">{workspace?.name || "Workspace"}</div>
            </div>
          </div>
          <button
            type="button"
            onClick={handleLogout}
            className="btn-morph rounded-xl p-1.5 text-claude-muted hover:bg-white/70 hover:text-claude-ink"
            title="Log out"
          >
            <LogOut className="h-4 w-4" />
          </button>
        </div>

        <div className="space-y-2 border-b border-claude-border/60 p-3">
          <button
            type="button"
            onClick={startNewChat}
            className="btn-morph flex w-full items-center gap-2 rounded-2xl border border-claude-border/80 bg-white/75 px-3.5 py-2.5 text-xs font-medium text-claude-ink hover:border-claude-accent/40 hover:bg-white"
          >
            <Plus className="h-3.5 w-3.5 text-claude-accent" /> New chat
          </button>
          <div className="grid grid-cols-2 gap-1.5">
            <button
              type="button"
              onClick={() => setShowContext(true)}
              className="btn-morph flex items-center justify-center gap-1.5 rounded-xl border border-claude-border/70 bg-white/55 px-2.5 py-2 text-[11px] font-medium text-claude-ink/85 hover:bg-white"
            >
              <Building2 className="h-3.5 w-3.5" /> Context
            </button>
            <label className="btn-morph flex cursor-pointer items-center justify-center gap-1.5 rounded-xl bg-claude-ink px-2.5 py-2 text-[11px] font-medium text-[#fcfbf8] hover:bg-[#32302b]">
              <Upload className="h-3.5 w-3.5" /> {uploading ? "Loading…" : "Upload"}
              <input
                ref={fileRef}
                type="file"
                accept=".csv,.tsv,.parquet,.json,.ndjson,.jsonl,.xlsx,.xls"
                className="hidden"
                disabled={uploading}
                onChange={handleUpload}
              />
            </label>
          </div>
        </div>

        <div className="flex-1 space-y-5 overflow-y-auto p-3 text-xs">
          <div>
            <div className="mb-1.5 px-2 text-[10px] font-semibold uppercase tracking-[0.08em] text-claude-muted/80">
              Recent Chats
            </div>
            <div className="space-y-0.5">
              {chats.length === 0 ? (
                <p className="px-2 py-1 text-[11px] text-claude-muted/70">No conversations yet.</p>
              ) : (
                chats.map((c) => (
                  <div
                    key={c.id}
                    className={`group flex items-center justify-between gap-1 rounded-xl px-2.5 py-1.5 transition-all duration-200 ${
                      activeChatId === c.id && tab === "chat"
                        ? "bg-white/90 text-claude-ink shadow-sm ring-1 ring-claude-border/60"
                        : "text-claude-muted hover:bg-white/55 hover:text-claude-ink"
                    }`}
                  >
                    <button
                      type="button"
                      onClick={() => selectChat(c.id)}
                      className={`min-w-0 flex-1 truncate py-0.5 text-left ${
                        activeChatId === c.id && tab === "chat" ? "font-medium" : ""
                      }`}
                    >
                      {c.title}
                    </button>
                    <button
                      type="button"
                      onClick={() => handleDeleteChat(c.id)}
                      className="rounded-lg p-1 text-claude-muted/70 opacity-0 transition hover:bg-rose-50 hover:text-rose-600 group-hover:opacity-100"
                      title="Delete chat"
                    >
                      <Trash2 className="h-3 w-3" />
                    </button>
                  </div>
                ))
              )}
            </div>
          </div>

          <div>
            <div className="mb-1.5 px-2 text-[10px] font-semibold uppercase tracking-[0.08em] text-claude-muted/80">
              Datasets
            </div>
            <div className="space-y-1">
              {datasets.length === 0 ? (
                <p className="px-2 py-1 text-[11px] text-claude-muted/70">No datasets uploaded.</p>
              ) : (
                datasets.map((ds) => (
                  <button
                    key={ds.id}
                    type="button"
                    onClick={() => selectDataset(ds)}
                    className={`btn-morph w-full rounded-xl px-2.5 py-2 text-left ${
                      activeDataset?.id === ds.id
                        ? "bg-claude-ink text-[#fcfbf8] shadow-sm"
                        : "text-claude-ink/85 hover:bg-white/65"
                    }`}
                  >
                    <div className="truncate text-xs font-medium">{ds.name}</div>
                    <div className={`mt-0.5 text-[10px] ${activeDataset?.id === ds.id ? "text-zinc-300" : "text-claude-muted"}`}>
                      {ds.row_count.toLocaleString()} rows · Score {ds.health_score}
                    </div>
                  </button>
                ))
              )}
            </div>
          </div>
        </div>
      </aside>

      {/* Main liquid-glass canvas */}
      <main className="glass-panel relative z-10 flex min-w-0 flex-1 flex-col overflow-hidden rounded-[28px]">
        <header className="flex items-center justify-between border-b border-claude-border/60 px-6 py-3">
          {/* Morphing sliding pill nav */}
          <nav className="relative grid grid-cols-3 rounded-full border border-claude-border/80 bg-[#efece4]/70 p-1 text-xs backdrop-blur-md">
            <div
              className="pointer-events-none absolute bottom-1 top-1 w-[calc(33.333%-2.66px)] rounded-full bg-white shadow-sm transition-transform duration-300 ease-[cubic-bezier(0.22,1,0.36,1)]"
              style={{ transform: `translateX(calc(${activeTabIndex * 100}% + ${4}px))` }}
            />
            {TABS.map((item) => (
              <button
                key={item.id}
                type="button"
                onClick={() => setTab(item.id)}
                className={`relative z-10 inline-flex items-center justify-center gap-1.5 rounded-full px-4 py-1.5 font-medium transition-colors ${
                  tab === item.id ? "text-claude-ink" : "text-claude-muted hover:text-claude-ink"
                }`}
              >
                {item.icon}
                {item.label}
              </button>
            ))}
          </nav>

          <span className="text-xs text-claude-muted">{user.email}</span>
        </header>

        {bannerError && (
          <div className="animate-fade-in flex items-center justify-between border-b border-rose-200/80 bg-rose-50/90 px-6 py-2 text-xs text-rose-700 backdrop-blur-md">
            <span>{bannerError}</span>
            <button type="button" onClick={() => setBannerError("")} className="font-medium hover:underline">
              Dismiss
            </button>
          </div>
        )}

        <div key={tab} className="animate-fade-in flex min-h-0 flex-1 flex-col">
          {tab === "chat" && (
            <ChatWorkbench
              chatId={activeChatId}
              dataset={activeDataset}
              messages={messages}
              mode={mode}
              onModeChange={setMode}
              sending={sending}
              onSend={handleSend}
            />
          )}
          {tab === "data" && (
            <DataExplorer
              dataset={activeDataset}
              connectors={connectors}
              onDeleted={(id) => {
                setDatasets((prev) => prev.filter((d) => d.id !== id));
                if (activeDataset?.id === id) setActiveDataset(null);
              }}
            />
          )}
          {tab === "streams" && workspace && (
            <StreamMonitor
              workspaceId={workspace.id}
              streams={streams}
              onStreamCreated={(s) => setStreams((prev) => [s, ...prev])}
              onInvestigate={handleInvestigateAnomaly}
            />
          )}
        </div>
      </main>

      {showContext && workspace && (
        <ContextModal
          workspace={workspace}
          onSaved={(updated) => setWorkspace(updated)}
          onClose={() => setShowContext(false)}
        />
      )}
    </div>
  );
}
