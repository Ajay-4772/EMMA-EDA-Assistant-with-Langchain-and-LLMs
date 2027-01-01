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
    return <main className="flex min-h-screen items-center justify-center text-sm text-zinc-500">Loading EMMA...</main>;
  }

  if (!user) {
    return <AuthView onAuthenticated={setUser} />;
  }

  return (
    <div className="flex h-screen overflow-hidden bg-[#f6f6f3]">
      {/* Sidebar */}
      <aside className="flex w-72 shrink-0 flex-col border-r border-zinc-200 bg-white">
        <div className="flex items-center justify-between border-b border-zinc-100 px-4 py-3.5">
          <div className="flex items-center gap-2.5">
            <div className="grid h-8 w-8 place-items-center rounded-xl bg-zinc-950 text-xs font-bold text-white">E</div>
            <div className="min-w-0">
              <div className="truncate text-sm font-semibold text-zinc-950">EMMA v3</div>
              <div className="truncate text-[11px] text-zinc-500">{workspace?.name || "Workspace"}</div>
            </div>
          </div>
          <button
            type="button"
            onClick={handleLogout}
            className="rounded-lg p-1.5 text-zinc-400 hover:bg-zinc-100 hover:text-zinc-700"
            title="Log out"
          >
            <LogOut className="h-4 w-4" />
          </button>
        </div>

        <div className="space-y-1.5 border-b border-zinc-100 p-3">
          <button
            type="button"
            onClick={() => setShowContext(true)}
            className="flex w-full items-center gap-2 rounded-xl border border-zinc-200 px-3 py-2 text-xs font-medium text-zinc-700 hover:bg-zinc-50"
          >
            <Building2 className="h-3.5 w-3.5" /> Company Context & KPIs
          </button>
          <label className="flex w-full cursor-pointer items-center justify-center gap-2 rounded-xl bg-zinc-950 px-3 py-2 text-xs font-medium text-white hover:bg-zinc-800">
            <Upload className="h-3.5 w-3.5" /> {uploading ? "Uploading..." : "Upload Dataset"}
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

        <div className="flex-1 space-y-4 overflow-y-auto p-3 text-xs">
          <div>
            <div className="mb-1.5 flex items-center justify-between px-1">
              <span className="font-semibold uppercase tracking-wider text-zinc-400 text-[10px]">Chats</span>
              <button type="button" onClick={startNewChat} className="inline-flex items-center gap-0.5 text-zinc-500 hover:text-zinc-900">
                <Plus className="h-3.5 w-3.5" /> New
              </button>
            </div>
            <div className="space-y-1">
              {chats.length === 0 ? (
                <p className="px-2 py-1 text-zinc-400">No chats yet.</p>
              ) : (
                chats.map((c) => (
                  <div
                    key={c.id}
                    className={`group flex items-center justify-between gap-1 rounded-lg px-2 py-1 transition ${
                      activeChatId === c.id && tab === "chat" ? "bg-zinc-100 text-zinc-950" : "text-zinc-600 hover:bg-zinc-50"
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
                      className="rounded p-1 text-zinc-400 opacity-0 transition hover:bg-rose-50 hover:text-rose-600 group-hover:opacity-100"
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
            <div className="mb-1.5 px-1 text-[10px] font-semibold uppercase tracking-wider text-zinc-400">Datasets</div>
            <div className="space-y-1">
              {datasets.length === 0 ? (
                <p className="px-2 py-1 text-zinc-400">No datasets uploaded.</p>
              ) : (
                datasets.map((ds) => (
                  <button
                    key={ds.id}
                    type="button"
                    onClick={() => selectDataset(ds)}
                    className={`w-full rounded-lg px-2.5 py-1.5 text-left transition ${
                      activeDataset?.id === ds.id ? "bg-zinc-950 text-white" : "text-zinc-700 hover:bg-zinc-50"
                    }`}
                  >
                    <div className="truncate font-medium">{ds.name}</div>
                    <div className={`text-[10px] ${activeDataset?.id === ds.id ? "text-zinc-300" : "text-zinc-400"}`}>
                      {ds.row_count.toLocaleString()} rows · Score {ds.health_score}
                    </div>
                  </button>
                ))
              )}
            </div>
          </div>
        </div>
      </aside>

      {/* Main Content */}
      <main className="flex min-w-0 flex-1 flex-col">
        <header className="flex items-center justify-between border-b border-zinc-200 bg-white px-5 py-2.5">
          <nav className="flex items-center gap-1 rounded-xl bg-zinc-100 p-1 text-xs">
            <TabButton active={tab === "chat"} onClick={() => setTab("chat")} icon={<MessageSquare className="h-3.5 w-3.5" />} label="Chat & Strategy" />
            <TabButton active={tab === "data"} onClick={() => setTab("data")} icon={<Database className="h-3.5 w-3.5" />} label="Explorer & Gaps" />
            <TabButton active={tab === "streams"} onClick={() => setTab("streams")} icon={<Activity className="h-3.5 w-3.5" />} label="Live Streams" />
          </nav>
          <span className="text-xs text-zinc-500">{user.email}</span>
        </header>

        {bannerError && (
          <div className="flex items-center justify-between bg-rose-50 px-5 py-2 text-xs text-rose-700 border-b border-rose-200">
            <span>{bannerError}</span>
            <button type="button" onClick={() => setBannerError("")} className="font-medium hover:underline">Dismiss</button>
          </div>
        )}

        <div className="flex min-h-0 flex-1 flex-col">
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

function TabButton({ active, onClick, icon, label }: { active: boolean; onClick: () => void; icon: React.ReactNode; label: string }) {
  return (
    <button
      type="button"
      onClick={onClick}
      className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 font-medium transition ${
        active ? "bg-white text-zinc-950 shadow-sm" : "text-zinc-500 hover:text-zinc-800"
      }`}
    >
      {icon}
      {label}
    </button>
  );
}
