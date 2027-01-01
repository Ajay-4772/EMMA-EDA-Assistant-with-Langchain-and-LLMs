"use client";

import { useEffect, useRef, useState } from "react";
import { Building2, Download, LogOut, Plus, Trash2, Upload } from "lucide-react";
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

  function startNewChat() {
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
      <main className="flex min-h-screen items-center justify-center bg-white text-sm text-neutral-500">
        Loading...
      </main>
    );
  }

  if (!user) {
    return <AuthView onAuthenticated={setUser} />;
  }

  return (
    <div className="flex h-screen flex-col overflow-hidden bg-white text-black">
      {/* Single unified top navbar containing all controls */}
      <header className="flex h-12 shrink-0 items-center justify-between gap-4 border-b border-neutral-200 bg-white px-4">
        <div className="flex items-center gap-5">
          <span className="text-sm font-semibold tracking-tight text-black">EMMA</span>
          <nav className="flex items-center gap-1 text-xs">
            {(["chat", "data", "streams"] as Tab[]).map((id) => (
              <button
                key={id}
                type="button"
                onClick={() => setTab(id)}
                className={`rounded-md px-2.5 py-1 font-medium capitalize transition ${
                  tab === id ? "bg-black text-white" : "text-neutral-600 hover:text-black"
                }`}
              >
                {id === "data" ? "Explorer" : id}
              </button>
            ))}
          </nav>
        </div>

        <div className="flex items-center gap-1 text-xs">
          <button
            type="button"
            onClick={startNewChat}
            className="inline-flex items-center gap-1 rounded-md px-2.5 py-1 text-neutral-700 transition hover:bg-neutral-100 hover:text-black"
            title="New chat"
          >
            <Plus className="h-3.5 w-3.5" /> New
          </button>
          <label
            className="inline-flex cursor-pointer items-center gap-1 rounded-md px-2.5 py-1 text-neutral-700 transition hover:bg-neutral-100 hover:text-black"
            title="Upload dataset"
          >
            <Upload className="h-3.5 w-3.5" /> {uploading ? "Uploading..." : "Upload"}
            <input
              ref={fileRef}
              type="file"
              accept=".csv,.tsv,.parquet,.json,.ndjson,.jsonl,.xlsx,.xls"
              className="hidden"
              disabled={uploading}
              onChange={handleUpload}
            />
          </label>
          <button
            type="button"
            onClick={() => setShowContext(true)}
            className="inline-flex items-center gap-1 rounded-md px-2.5 py-1 text-neutral-700 transition hover:bg-neutral-100 hover:text-black"
            title="Company context & KPIs"
          >
            <Building2 className="h-3.5 w-3.5" /> Context
          </button>
          <button
            type="button"
            onClick={() => setMode((m) => (m === "analyst" ? "executive" : "analyst"))}
            className="rounded-md px-2.5 py-1 capitalize text-neutral-700 transition hover:bg-neutral-100 hover:text-black"
            title="Toggle Analyst / Executive mode"
          >
            {mode}
          </button>
          {activeChatId && messages.length > 0 && (
            <a
              href={api.exportChatUrl(activeChatId)}
              className="inline-flex items-center gap-1 rounded-md px-2.5 py-1 text-neutral-700 transition hover:bg-neutral-100 hover:text-black"
              title="Export Decision Memo"
            >
              <Download className="h-3.5 w-3.5" /> Export
            </a>
          )}
          <span className="mx-1.5 h-4 w-px bg-neutral-200" />
          <span className="hidden text-[11px] text-neutral-500 sm:inline">{user.email}</span>
          <button
            type="button"
            onClick={handleLogout}
            className="rounded-md p-1.5 text-neutral-500 transition hover:bg-neutral-100 hover:text-black"
            title="Log out"
          >
            <LogOut className="h-3.5 w-3.5" />
          </button>
        </div>
      </header>

      {bannerError && (
        <div className="flex items-center justify-between border-b border-neutral-200 bg-neutral-100 px-5 py-1.5 text-xs text-black">
          <span>{bannerError}</span>
          <button type="button" onClick={() => setBannerError("")} className="font-medium underline">
            Dismiss
          </button>
        </div>
      )}

      {/* Body: box-free sidebar + clean full-height workspace */}
      <div className="flex min-h-0 flex-1 overflow-hidden">
        <aside className="flex w-56 shrink-0 flex-col space-y-5 overflow-y-auto border-r border-neutral-200 bg-neutral-50/70 px-3 py-4 text-xs">
          <div>
            <div className="mb-1.5 px-2 text-[10px] font-medium uppercase tracking-wider text-neutral-400">
              Chats
            </div>
            <div className="space-y-0.5">
              {chats.length === 0 ? (
                <p className="px-2 py-1 text-[11px] text-neutral-400">No chats yet</p>
              ) : (
                chats.map((c) => (
                  <div
                    key={c.id}
                    className={`group flex items-center justify-between gap-1 rounded-md px-2 py-1.5 transition ${
                      activeChatId === c.id && tab === "chat"
                        ? "bg-neutral-200/70 font-medium text-black"
                        : "text-neutral-600 hover:bg-neutral-200/40 hover:text-black"
                    }`}
                  >
                    <button
                      type="button"
                      onClick={() => selectChat(c.id)}
                      className="min-w-0 flex-1 truncate text-left"
                    >
                      {c.title}
                    </button>
                    <button
                      type="button"
                      onClick={() => handleDeleteChat(c.id)}
                      className="rounded p-0.5 text-neutral-400 opacity-0 transition hover:text-black group-hover:opacity-100"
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
            <div className="mb-1.5 px-2 text-[10px] font-medium uppercase tracking-wider text-neutral-400">
              Datasets
            </div>
            <div className="space-y-0.5">
              {datasets.length === 0 ? (
                <p className="px-2 py-1 text-[11px] text-neutral-400">No datasets</p>
              ) : (
                datasets.map((ds) => (
                  <button
                    key={ds.id}
                    type="button"
                    onClick={() => selectDataset(ds)}
                    className={`w-full rounded-md px-2 py-1.5 text-left transition ${
                      activeDataset?.id === ds.id
                        ? "bg-black text-white"
                        : "text-neutral-700 hover:bg-neutral-200/40 hover:text-black"
                    }`}
                  >
                    <div className="truncate font-medium">{ds.name}</div>
                    <div className={`text-[10px] ${activeDataset?.id === ds.id ? "text-neutral-300" : "text-neutral-400"}`}>
                      {ds.row_count.toLocaleString()} rows · {ds.health_score}
                    </div>
                  </button>
                ))
              )}
            </div>
          </div>
        </aside>

        <main className="flex min-w-0 flex-1 flex-col bg-white">
          {tab === "chat" && (
            <ChatWorkbench
              dataset={activeDataset}
              messages={messages}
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
        </main>
      </div>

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
