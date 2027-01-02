"use client";

import { useEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { ArrowLeft, Building2, Check, ChevronDown, Copy, Download, LogOut, Menu, MoreHorizontal, Pencil, Plus, Share2, Trash2, Upload, X } from "lucide-react";
import AuthView from "@/components/AuthView";
import ChatWorkbench from "@/components/ChatWorkbench";
import ConfirmModal from "@/components/ConfirmModal";
import ContextModal from "@/components/ContextModal";
import CustomDashboardView from "@/components/CustomDashboardView";
import DataExplorer from "@/components/DataExplorer";
import SessionTimeoutGuard from "@/components/SessionTimeoutGuard";
import StreamMonitor from "@/components/StreamMonitor";
import ThemeToggle from "@/components/ThemeToggle";
import { api } from "@/lib/api";
import type { ChatMessage, ChatSummary, ConnectorInfo, Dataset, StreamSource, User, Workspace } from "@/types";

type Tab = "chat" | "data" | "dashboards" | "streams";

export default function HomePage() {
  const [user, setUser] = useState<User | null>(null);
  const [checking, setChecking] = useState(true);
  const [restoring, setRestoring] = useState(false);
  const [workspace, setWorkspace] = useState<Workspace | null>(null);
  const [datasets, setDatasets] = useState<Dataset[]>([]);
  const [activeDataset, setActiveDataset] = useState<Dataset | null>(null);
  const [secondaryDataset, setSecondaryDataset] = useState<Dataset | null>(null);
  const [connectors, setConnectors] = useState<ConnectorInfo[]>([]);
  const [streams, setStreams] = useState<StreamSource[]>([]);
  const [chats, setChats] = useState<ChatSummary[]>([]);
  const [activeChatId, setActiveChatId] = useState<string | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [datasetNotices, setDatasetNotices] = useState<{ afterMessageCount: number; dataset: Dataset }[]>([]);
  const [mode, setMode] = useState<"analyst" | "executive">("analyst");
  const [tab, setTab] = useState<Tab>("chat");
  const [navOpen, setNavOpen] = useState(false);
  const [profileOpen, setProfileOpen] = useState(false);
  const [modeMenuOpen, setModeMenuOpen] = useState(false);
  const [showContext, setShowContext] = useState(false);
  const [showDatasetModal, setShowDatasetModal] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [uploadingName, setUploadingName] = useState("");
  const [sending, setSending] = useState(false);
  const [chatMenuOpen, setChatMenuOpen] = useState(false);
  const [sidebarChatMenuId, setSidebarChatMenuId] = useState<string | null>(null);
  const [sidebarChatMenuPos, setSidebarChatMenuPos] = useState<{ top?: number; bottom?: number; left: number; openUp: boolean } | null>(null);
  const sidebarMenuRef = useRef<HTMLDivElement | null>(null);
  const [renamingChatId, setRenamingChatId] = useState<string | null>(null);
  const [renameDraft, setRenameDraft] = useState("");
  const [shareCopied, setShareCopied] = useState(false);
  const [confirmTarget, setConfirmTarget] = useState<{ type: "chat" | "dataset"; id: string; name: string } | null>(null);
  const [deletingTarget, setDeletingTarget] = useState(false);
  const [bannerError, setBannerError] = useState("");
  const fileRef = useRef<HTMLInputElement | null>(null);
  const sessionRestoredRef = useRef(false);
  const chatCacheRef = useRef<Map<string, ChatMessage[]>>(new Map());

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

  useEffect(() => {
    if (!sidebarChatMenuId) return;
    function closeMenu() {
      setSidebarChatMenuId(null);
      setSidebarChatMenuPos(null);
    }
    function onPointerDown(e: MouseEvent) {
      if (sidebarMenuRef.current && !sidebarMenuRef.current.contains(e.target as Node)) {
        closeMenu();
      }
    }
    function onKeyDown(e: KeyboardEvent) {
      if (e.key === "Escape") closeMenu();
    }
    document.addEventListener("mousedown", onPointerDown);
    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("resize", closeMenu);
    window.addEventListener("scroll", closeMenu, true);
    return () => {
      document.removeEventListener("mousedown", onPointerDown);
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("resize", closeMenu);
      window.removeEventListener("scroll", closeMenu, true);
    };
  }, [sidebarChatMenuId]);

  useEffect(() => {
    if (!bannerError) return;
    const timer = setTimeout(() => setBannerError(""), 4000);
    return () => clearTimeout(timer);
  }, [bannerError]);

  useEffect(() => {
    if (!showDatasetModal) return;
    function onKeyDown(e: KeyboardEvent) {
      if (e.key === "Escape") setShowDatasetModal(false);
    }
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [showDatasetModal]);

  useEffect(() => {
    function hashToTab(hash: string): Tab {
      if (hash === "#explorer") return "data";
      if (hash === "#dashboards") return "dashboards";
      if (hash === "#streams") return "streams";
      return "chat";
    }
    if (window.location.hash) {
      setTab(hashToTab(window.location.hash));
    }
    function onPopState() {
      setShowDatasetModal(false);
      setShowContext(false);
      setNavOpen(false);
      setTab(hashToTab(window.location.hash));
    }
    window.addEventListener("popstate", onPopState);
    return () => window.removeEventListener("popstate", onPopState);
  }, []);

  function navigateTab(next: Tab) {
    setTab(next);
    const hash = next === "data" ? "#explorer" : next === "chat" ? "#chat" : `#${next}`;
    if (typeof window !== "undefined" && window.location.hash !== hash) {
      window.history.pushState({ tab: next }, "", hash);
    }
  }

  async function loadWorkspaceData() {
    const hasSavedSession =
      typeof window !== "undefined" &&
      Boolean(
        sessionStorage.getItem("emma_active_chat_id") ||
          sessionStorage.getItem("emma_active_dataset_id")
      );
    if (hasSavedSession) setRestoring(true);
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

      // Restore the user's active working view in parallel across page refreshes (cleared on Logout)
      if (typeof window !== "undefined") {
        const savedMode = sessionStorage.getItem("emma_mode");
        if (savedMode === "analyst" || savedMode === "executive") setMode(savedMode);

        const savedChatId = sessionStorage.getItem("emma_active_chat_id");
        const savedDsId = sessionStorage.getItem("emma_active_dataset_id");
        const savedSecId = sessionStorage.getItem("emma_secondary_dataset_id");

        const tasks: Promise<void>[] = [];
        if (savedChatId && chRes.chats.some((c) => c.id === savedChatId)) {
          tasks.push(
            api
              .getChat(savedChatId)
              .then(async (chatRes) => {
                setActiveChatId(savedChatId);
                setMessages(chatRes.messages);
                if (!savedDsId && chatRes.chat.dataset_id) {
                  const fullDs = await api.getDataset(chatRes.chat.dataset_id);
                  setActiveDataset(fullDs);
                }
              })
              .catch(() => {
                sessionStorage.removeItem("emma_active_chat_id");
              })
          );
        }
        if (savedDsId && dsRes.datasets.some((d) => d.id === savedDsId)) {
          tasks.push(
            api
              .getDataset(savedDsId)
              .then((fullDs) => setActiveDataset(fullDs))
              .catch(() => {
                sessionStorage.removeItem("emma_active_dataset_id");
              })
          );
        }
        if (tasks.length > 0) await Promise.all(tasks);

        if (savedSecId && dsRes.datasets.some((d) => d.id === savedSecId)) {
          const sec = dsRes.datasets.find((d) => d.id === savedSecId) || null;
          setSecondaryDataset(sec);
        }
      }
      sessionRestoredRef.current = true;
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Failed to load workspace.";
      const lower = msg.toLowerCase();
      if (lower.includes("authentication required") || lower.includes("invalid or expired")) {
        setUser(null);
        setWorkspace(null);
        return;
      }
      setBannerError(msg);
    } finally {
      setRestoring(false);
    }
  }

  async function selectDataset(ds: Dataset) {
    setBannerError("");
    try {
      const full = await api.getDataset(ds.id);
      setActiveDataset(full);
      setNavOpen(false);
      setShowDatasetModal(true);
    } catch (err) {
      setBannerError(err instanceof Error ? err.message : "Failed to load dataset.");
    }
  }

  async function uploadFile(file: File) {
    if (!workspace) {
      setBannerError("Workspace is still loading. Please try again in a moment.");
      return;
    }
    setUploading(true);
    setUploadingName(file.name);
    setBannerError("");
    try {
      const uploaded = await api.uploadDataset(workspace.id, file);
      setDatasets((prev) => [uploaded, ...prev.filter((d) => d.id !== uploaded.id)]);
      setActiveDataset(uploaded);
      const countAtUpload = messages.length;
      setDatasetNotices((prev) => [
        ...prev.filter((n) => !(n.dataset.id === uploaded.id && n.afterMessageCount === countAtUpload)),
        { afterMessageCount: countAtUpload, dataset: uploaded },
      ]);
      setTab("chat");
      navigateTab("chat");
      setNavOpen(false);
    } catch (err) {
      setBannerError(err instanceof Error ? err.message : "Upload failed.");
    } finally {
      setUploading(false);
      setUploadingName("");
      if (fileRef.current) fileRef.current.value = "";
    }
  }

  async function handleUpload(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (file) await uploadFile(file);
  }

  async function selectChat(chatId: string) {
    setBannerError("");
    // Switch tabs and close drawer IMMEDIATELY (0ms perceived latency)
    setActiveChatId(chatId);
    setDatasetNotices([]);
    setNavOpen(false);
    navigateTab("chat");

    const cached = chatCacheRef.current.get(chatId);
    if (cached) setMessages(cached);

    try {
      const res = await api.getChat(chatId);
      chatCacheRef.current.set(chatId, res.messages);
      setMessages(res.messages);
      if (res.chat.dataset_id) {
        const localMatch = datasets.find((d) => d.id === res.chat.dataset_id);
        if (localMatch) setActiveDataset(localMatch);
        // Hydrate full dataset profile in the background without blocking chat render
        api
          .getDataset(res.chat.dataset_id)
          .then((ds) => setActiveDataset(ds))
          .catch(() => {});
      }
    } catch (err) {
      setBannerError(err instanceof Error ? err.message : "Failed to load chat.");
    }
  }

  function startNewChat() {
    setActiveChatId(null);
    setMessages([]);
    setActiveDataset(null);
    setSecondaryDataset(null);
    setDatasetNotices([]);
    if (typeof window !== "undefined") {
      sessionStorage.removeItem("emma_active_chat_id");
      sessionStorage.removeItem("emma_active_dataset_id");
      sessionStorage.removeItem("emma_secondary_dataset_id");
    }
    if (fileRef.current) fileRef.current.value = "";
    navigateTab("chat");
    setNavOpen(false);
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
      const res = await api.sendMessage(
        chatId,
        text,
        mode,
        activeDataset?.id ?? null,
        secondaryDataset?.id ?? null
      );
      setMessages((prev) => [...prev, res.user_message, res.assistant_message]);
    } catch (err) {
      setBannerError(err instanceof Error ? err.message : "Analysis failed.");
    } finally {
      setSending(false);
    }
  }

  function startRenameChat(chatId: string, currentTitle: string) {
    setRenamingChatId(chatId);
    setRenameDraft(currentTitle);
    setSidebarChatMenuId(null);
    setChatMenuOpen(false);
    setNavOpen(true);
  }

  async function commitRenameChat(chatId: string) {
    const trimmed = renameDraft.trim();
    const existing = chats.find((c) => c.id === chatId);
    setRenamingChatId(null);
    if (!trimmed || !existing || trimmed === existing.title) return;
    try {
      const updated = await api.renameChat(chatId, trimmed);
      setChats((prev) => prev.map((c) => (c.id === chatId ? { ...c, title: updated.title } : c)));
    } catch (err) {
      setBannerError(err instanceof Error ? err.message : "Failed to rename chat.");
    }
  }

  async function handleConfirmDelete() {
    if (!confirmTarget) return;
    setDeletingTarget(true);
    setBannerError("");
    try {
      if (confirmTarget.type === "chat") {
        await api.deleteChat(confirmTarget.id);
        setChats((prev) => prev.filter((c) => c.id !== confirmTarget.id));
        if (activeChatId === confirmTarget.id) {
          setActiveChatId(null);
          setMessages([]);
        }
        setChatMenuOpen(false);
      } else {
        await api.deleteDataset(confirmTarget.id);
        setDatasets((prev) => prev.filter((d) => d.id !== confirmTarget.id));
        if (activeDataset?.id === confirmTarget.id) {
          setActiveDataset(null);
          setShowDatasetModal(false);
        }
      }
      setConfirmTarget(null);
    } catch (err) {
      setBannerError(err instanceof Error ? err.message : "Delete failed.");
    } finally {
      setDeletingTarget(false);
    }
  }

  async function handleShareChat() {
    if (!activeChatId) return;
    try {
      const { token } = await api.createShareLink(activeChatId);
      const url = `${window.location.origin}/share?token=${encodeURIComponent(token)}`;
      await navigator.clipboard.writeText(url);
      setShareCopied(true);
      setTimeout(() => setShareCopied(false), 2000);
    } catch (err) {
      setBannerError(err instanceof Error ? err.message : "Could not create share link.");
    }
  }

  async function handleInvestigateAnomaly(prompt: string) {
    setActiveChatId(null);
    setMessages([]);
    setTab("chat");
    setNavOpen(false);
    await handleSend(prompt);
  }

  useEffect(() => {
    if (typeof window === "undefined" || !sessionRestoredRef.current) return;
    if (activeChatId) sessionStorage.setItem("emma_active_chat_id", activeChatId);
    else sessionStorage.removeItem("emma_active_chat_id");
  }, [activeChatId]);

  useEffect(() => {
    if (typeof window === "undefined" || !sessionRestoredRef.current) return;
    if (activeDataset?.id) sessionStorage.setItem("emma_active_dataset_id", activeDataset.id);
    else sessionStorage.removeItem("emma_active_dataset_id");
  }, [activeDataset]);

  useEffect(() => {
    if (typeof window === "undefined" || !sessionRestoredRef.current) return;
    if (secondaryDataset?.id) sessionStorage.setItem("emma_secondary_dataset_id", secondaryDataset.id);
    else sessionStorage.removeItem("emma_secondary_dataset_id");
  }, [secondaryDataset]);

  useEffect(() => {
    if (typeof window === "undefined" || !sessionRestoredRef.current) return;
    sessionStorage.setItem("emma_mode", mode);
  }, [mode]);

  async function handleLogout() {
    sessionRestoredRef.current = false;
    if (typeof window !== "undefined") {
      sessionStorage.removeItem("emma_active_chat_id");
      sessionStorage.removeItem("emma_active_dataset_id");
      sessionStorage.removeItem("emma_secondary_dataset_id");
      sessionStorage.removeItem("emma_mode");
    }
    await api.logout();
    setUser(null);
    setWorkspace(null);
    setDatasets([]);
    setActiveDataset(null);
    setChats([]);
    setMessages([]);
    setDatasetNotices([]);
    setActiveChatId(null);
    setNavOpen(false);
    setProfileOpen(false);
  }

  if (checking || restoring) {
    return (
      <main className="flex min-h-screen items-center justify-center bg-white">
        <div className="flex items-center gap-1.5" role="status" aria-label="Loading">
          <span className="h-2 w-2 animate-dot-pulse rounded-full bg-black" style={{ animationDelay: "0ms" }} />
          <span className="h-2 w-2 animate-dot-pulse rounded-full bg-black" style={{ animationDelay: "180ms" }} />
          <span className="h-2 w-2 animate-dot-pulse rounded-full bg-black" style={{ animationDelay: "360ms" }} />
        </div>
      </main>
    );
  }

  if (!user) {
    return <AuthView onAuthenticated={setUser} />;
  }

  const initial = (user.name || user.email || "U").charAt(0).toUpperCase();

  return (
    <div className="relative flex h-screen flex-col overflow-hidden bg-white text-black">
      <input
        ref={fileRef}
        type="file"
        accept=".csv,.tsv,.parquet,.json,.ndjson,.jsonl,.xlsx,.xls"
        className="hidden"
        disabled={uploading}
        onChange={handleUpload}
      />

      {/* Minimal floating top-left menu toggle (+ quick Back arrow on Explorer / Dashboards / Streams) */}
      <div className="fixed left-3 top-3 z-50 flex items-center gap-2">
        <button
          type="button"
          onClick={() => {
            setNavOpen((v) => !v);
            setProfileOpen(false);
            setChatMenuOpen(false);
          }}
          className="press grid h-9 w-9 place-items-center rounded-xl border border-neutral-200 bg-white/95 text-black shadow-sm backdrop-blur-md hover:bg-neutral-100"
          aria-label={navOpen ? "Close menu" : "Open menu"}
          aria-expanded={navOpen}
        >
          {navOpen ? <X className="h-4 w-4" /> : <Menu className="h-4 w-4" />}
        </button>
        {tab !== "chat" && !navOpen && (
          <button
            type="button"
            onClick={() => navigateTab("chat")}
            className="press inline-flex h-9 items-center gap-1 rounded-xl border border-neutral-200 bg-white/95 px-2.5 text-xs font-medium text-black shadow-sm backdrop-blur-md hover:bg-neutral-100"
            aria-label="Back to Chat"
            title="Back to Chat"
          >
            <ArrowLeft className="h-4 w-4" />
          </button>
        )}
      </div>

      {/* Top-right Chat options menu (Share, Export, Delete) */}
      {tab === "chat" && activeChatId && (
        <div className="fixed right-3 top-3 z-50">
          <button
            type="button"
            onClick={() => setChatMenuOpen((v) => !v)}
            className="press grid h-9 w-9 place-items-center rounded-xl border border-neutral-200 bg-white/95 text-black shadow-sm backdrop-blur-md hover:bg-neutral-100"
            aria-label="Chat options"
            aria-expanded={chatMenuOpen}
          >
            <MoreHorizontal className="h-4 w-4" />
          </button>

          {chatMenuOpen && (
            <div className="animate-pop-in absolute right-0 top-11 w-52 rounded-xl border border-neutral-200 bg-white p-1.5 text-xs shadow-xl">
              <button
                type="button"
                onClick={() => {
                  const title = chats.find((c) => c.id === activeChatId)?.title || "";
                  startRenameChat(activeChatId, title);
                }}
                className="flex w-full items-center gap-2.5 rounded-lg px-3 py-2 text-left text-neutral-800 hover:bg-neutral-100"
              >
                <Pencil className="h-3.5 w-3.5" />
                <span>Rename</span>
              </button>
              <button
                type="button"
                onClick={handleShareChat}
                className="flex w-full items-center gap-2.5 rounded-lg px-3 py-2 text-left text-neutral-800 hover:bg-neutral-100"
              >
                {shareCopied ? <Check className="h-3.5 w-3.5" /> : <Share2 className="h-3.5 w-3.5" />}
                <span>{shareCopied ? "Share link copied!" : "Share read-only link"}</span>
              </button>
              <button
                type="button"
                onClick={() => {
                  navigator.clipboard.writeText(window.location.href);
                  setShareCopied(true);
                  setTimeout(() => setShareCopied(false), 1500);
                }}
                className="flex w-full items-center gap-2.5 rounded-lg px-3 py-2 text-left text-neutral-800 hover:bg-neutral-100"
              >
                <Copy className="h-3.5 w-3.5" />
                <span>Copy app link</span>
              </button>
              {messages.length > 0 && (
                <>
                  <div className="my-1 h-px bg-neutral-100" />
                  <a
                    href={api.exportChatUrl(activeChatId, "md")}
                    onClick={() => setChatMenuOpen(false)}
                    className="flex w-full items-center gap-2.5 rounded-lg px-3 py-2 text-left text-neutral-800 hover:bg-neutral-100"
                  >
                    <Download className="h-3.5 w-3.5" /> Export Markdown
                  </a>
                  <a
                    href={api.exportChatUrl(activeChatId, "html")}
                    onClick={() => setChatMenuOpen(false)}
                    className="flex w-full items-center gap-2.5 rounded-lg px-3 py-2 text-left text-neutral-800 hover:bg-neutral-100"
                  >
                    <Download className="h-3.5 w-3.5" /> Export Report (.html)
                  </a>
                  <a
                    href={api.exportChatUrl(activeChatId, "json")}
                    onClick={() => setChatMenuOpen(false)}
                    className="flex w-full items-center gap-2.5 rounded-lg px-3 py-2 text-left text-neutral-800 hover:bg-neutral-100"
                  >
                    <Download className="h-3.5 w-3.5" /> Export JSON
                  </a>
                </>
              )}
              <div className="my-1 h-px bg-neutral-100" />
              <button
                type="button"
                onClick={() => {
                  const title = chats.find((c) => c.id === activeChatId)?.title || "this chat";
                  setChatMenuOpen(false);
                  setConfirmTarget({ type: "chat", id: activeChatId, name: title });
                }}
                className="flex w-full items-center gap-2.5 rounded-lg px-3 py-2 text-left text-red-600 hover:bg-red-50"
              >
                <Trash2 className="h-3.5 w-3.5" /> Delete chat
              </button>
            </div>
          )}
        </div>
      )}

      {/* Bright white frosted backdrop when drawer is open */}
      {navOpen && (
        <div
          className="animate-fade-in fixed inset-0 z-30 bg-white/75 backdrop-blur-[2px]"
          onClick={() => {
            setNavOpen(false);
            setProfileOpen(false);
          }}
          aria-hidden="true"
        />
      )}

      {/* Slide-out navbar drawer */}
      <aside
        className={`fixed bottom-0 left-0 top-0 z-40 flex w-72 flex-col border-r border-neutral-200 bg-white pt-14 shadow-[0_12px_40px_rgba(0,0,0,0.08)] transition-transform duration-300 ease-[cubic-bezier(0.22,1,0.36,1)] ${
          navOpen ? "translate-x-0" : "-translate-x-full pointer-events-none"
        }`}
      >
        <div className="flex-1 space-y-5 overflow-y-auto px-4 py-3 text-xs">
          <div>
            <div className="space-y-0.5">
              {(["chat", "data", "dashboards", "streams"] as Tab[]).map((id) => (
                <button
                  key={id}
                  type="button"
                  onClick={() => {
                    navigateTab(id);
                    setNavOpen(false);
                  }}
                  className={`press w-full rounded-xl px-2.5 py-2 text-left text-sm font-medium capitalize ${
                    tab === id
                      ? "bg-black text-white shadow-sm"
                      : "text-neutral-700 hover:translate-x-0.5 hover:bg-neutral-100 hover:text-black"
                  }`}
                >
                  {id === "data" ? "Explorer" : id === "dashboards" ? "Dashboards" : id}
                </button>
              ))}
            </div>
          </div>

          <div>
            <div className="mb-1.5 px-2 text-[10px] font-medium uppercase tracking-wider text-neutral-400">
              Actions
            </div>
            <div className="space-y-0.5">
              <button
                type="button"
                onClick={startNewChat}
                className="flex w-full items-center gap-2.5 rounded-lg px-2.5 py-2 text-left text-neutral-800 transition hover:bg-neutral-100"
              >
                <Plus className="h-4 w-4" /> New chat
              </button>
              <button
                type="button"
                disabled={uploading}
                onClick={() => fileRef.current?.click()}
                className="flex w-full items-center gap-2.5 rounded-lg px-2.5 py-2 text-left text-neutral-800 transition hover:bg-neutral-100 disabled:opacity-40"
              >
                <Upload className="h-4 w-4" /> {uploading ? "Uploading..." : "Upload dataset"}
              </button>
              <button
                type="button"
                onClick={() => {
                  setShowContext(true);
                  setNavOpen(false);
                }}
                className="flex w-full items-center gap-2.5 rounded-lg px-2.5 py-2 text-left text-neutral-800 transition hover:bg-neutral-100"
              >
                <Building2 className="h-4 w-4" /> Company context
              </button>
              <div className="relative">
                <button
                  type="button"
                  onClick={() => setModeMenuOpen((v) => !v)}
                  aria-expanded={modeMenuOpen}
                  aria-haspopup="listbox"
                  className="press flex w-full items-center justify-between rounded-lg px-2.5 py-2 text-left text-neutral-800 hover:bg-neutral-100"
                >
                  <span>Mode</span>
                  <span className="inline-flex items-center gap-1 rounded bg-neutral-100 px-2 py-0.5 text-[11px] font-medium capitalize text-black">
                    {mode}
                    <ChevronDown
                      className={`h-3 w-3 transition-transform duration-200 ${modeMenuOpen ? "rotate-180" : ""}`}
                    />
                  </span>
                </button>
                {modeMenuOpen && (
                  <div
                    role="listbox"
                    className="animate-pop-in mt-1 space-y-0.5 rounded-xl border border-neutral-200 bg-white p-1.5 shadow-lg"
                  >
                    {(
                      [
                        { id: "analyst", label: "Analyst", desc: "Detailed SQL, charts & deep dives" },
                        { id: "executive", label: "Executive", desc: "Concise business takeaways" },
                      ] as const
                    ).map((opt) => (
                      <button
                        key={opt.id}
                        type="button"
                        role="option"
                        aria-selected={mode === opt.id}
                        onClick={() => {
                          setMode(opt.id);
                          setModeMenuOpen(false);
                        }}
                        className={`press flex w-full items-center justify-between rounded-lg px-2.5 py-2 text-left ${
                          mode === opt.id
                            ? "bg-black text-white"
                            : "text-neutral-800 hover:bg-neutral-100"
                        }`}
                      >
                        <div>
                          <div className="text-xs font-medium">{opt.label}</div>
                          <div
                            className={`text-[10px] ${
                              mode === opt.id ? "text-neutral-300" : "text-neutral-500"
                            }`}
                          >
                            {opt.desc}
                          </div>
                        </div>
                        {mode === opt.id && <Check className="h-3.5 w-3.5 shrink-0" />}
                      </button>
                    ))}
                  </div>
                )}
              </div>
              <ThemeToggle variant="row" />
              {activeChatId && messages.length > 0 && (
                <a
                  href={api.exportChatUrl(activeChatId)}
                  onClick={() => setNavOpen(false)}
                  className="flex w-full items-center gap-2.5 rounded-lg px-2.5 py-2 text-left text-neutral-800 transition hover:bg-neutral-100"
                >
                  <Download className="h-4 w-4" /> Export Memo
                </a>
              )}
            </div>
          </div>

          <div>
            <div className="mb-1.5 px-2 text-[11px] font-semibold uppercase tracking-wider text-neutral-400">
              Chats
            </div>
            <div className="space-y-0.5 text-sm">
              {chats.length === 0 ? (
                <p className="px-2.5 py-1 text-xs text-neutral-400">No chats yet</p>
              ) : (
                chats.map((c) => (
                  <div
                    key={c.id}
                    className={`group relative flex items-center justify-between gap-1 rounded-lg px-2.5 py-2 transition ${
                      activeChatId === c.id && tab === "chat"
                        ? "bg-neutral-100 font-medium text-black"
                        : "text-neutral-700 hover:bg-neutral-50 hover:text-black"
                    }`}
                  >
                    {renamingChatId === c.id ? (
                      <input
                        type="text"
                        autoFocus
                        value={renameDraft}
                        maxLength={120}
                        onChange={(e) => setRenameDraft(e.target.value)}
                        onKeyDown={(e) => {
                          if (e.key === "Enter") {
                            e.preventDefault();
                            commitRenameChat(c.id);
                          } else if (e.key === "Escape") {
                            setRenamingChatId(null);
                          }
                        }}
                        onBlur={() => commitRenameChat(c.id)}
                        className="min-w-0 flex-1 rounded-md border border-neutral-300 bg-white px-2 py-0.5 text-sm text-black outline-none focus:border-black"
                        aria-label="Rename chat"
                      />
                    ) : (
                      <>
                        <button
                          type="button"
                          onClick={() => {
                            setSidebarChatMenuId(null);
                            selectChat(c.id);
                          }}
                          className="min-w-0 flex-1 truncate text-left"
                        >
                          {c.title}
                        </button>
                        <button
                          type="button"
                          onClick={(e) => {
                            e.stopPropagation();
                            if (sidebarChatMenuId === c.id) {
                              setSidebarChatMenuId(null);
                              setSidebarChatMenuPos(null);
                              return;
                            }
                            const rect = e.currentTarget.getBoundingClientRect();
                            const menuW = 176;
                            const estimatedH = 168;
                            const spaceBelow = window.innerHeight - rect.bottom;
                            const openUp = spaceBelow < estimatedH + 72 && rect.top > estimatedH;
                            const left = Math.max(8, Math.min(rect.right - menuW, window.innerWidth - menuW - 8));
                            setSidebarChatMenuPos(
                              openUp
                                ? { bottom: Math.max(8, window.innerHeight - rect.top + 6), left, openUp: true }
                                : { top: Math.min(rect.bottom + 6, window.innerHeight - estimatedH - 8), left, openUp: false }
                            );
                            setSidebarChatMenuId(c.id);
                          }}
                          className="shrink-0 rounded p-1 text-neutral-500 transition hover:bg-neutral-200 hover:text-black"
                          title="Chat options"
                          aria-label={`Options for ${c.title}`}
                        >
                          <MoreHorizontal className="h-4 w-4" />
                        </button>
                      </>
                    )}
                  </div>
                ))
              )}
            </div>
          </div>

          <div>
            <div className="mb-1.5 px-2 text-[11px] font-semibold uppercase tracking-wider text-neutral-400">
              Datasets
            </div>
            <div className="space-y-1 text-sm">
              {datasets.length === 0 ? (
                <p className="px-2.5 py-1 text-xs text-neutral-400">No datasets</p>
              ) : (
                datasets.map((ds) => (
                  <div
                    key={ds.id}
                    className={`group flex items-center justify-between gap-1 rounded-lg px-2.5 py-2 transition ${
                      activeDataset?.id === ds.id
                        ? "bg-neutral-100 font-medium text-black"
                        : "text-neutral-700 hover:bg-neutral-50 hover:text-black"
                    }`}
                  >
                    <button
                      type="button"
                      onClick={() => selectDataset(ds)}
                      className="min-w-0 flex-1 text-left"
                    >
                      <div className="truncate text-sm font-medium">{ds.name}</div>
                      <div className="text-[11px] font-normal text-neutral-500">
                        {ds.row_count.toLocaleString()} rows · {ds.health_score}
                      </div>
                    </button>
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation();
                        setConfirmTarget({ type: "dataset", id: ds.id, name: ds.name });
                      }}
                      className="shrink-0 rounded p-1 text-red-500 opacity-80 transition hover:bg-red-50 hover:text-red-600 hover:opacity-100"
                      title="Delete dataset"
                      aria-label={`Delete dataset ${ds.name}`}
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </div>
                ))
              )}
            </div>
          </div>
        </div>

        {/* Profile footer with interactive popover */}
        <div className="relative border-t border-neutral-200 p-3">
          {profileOpen && (
            <div className="animate-pop-in absolute bottom-16 left-3 right-3 origin-bottom rounded-xl border border-neutral-200 bg-white p-2 text-xs shadow-lg">
              <div className="border-b border-neutral-100 px-2.5 py-2">
                <div className="font-semibold text-black">{user.name || "User"}</div>
                <div className="truncate text-[11px] text-neutral-500">{user.email}</div>
                <div className="mt-1 inline-block rounded bg-neutral-100 px-1.5 py-0.5 text-[10px] font-medium text-neutral-700">
                  {user.role}
                </div>
              </div>
              <button
                type="button"
                onClick={() => {
                  setProfileOpen(false);
                  setShowContext(true);
                  setNavOpen(false);
                }}
                className="mt-1 flex w-full items-center gap-2 rounded-lg px-2.5 py-2 text-left text-neutral-800 hover:bg-neutral-100"
              >
                <Building2 className="h-3.5 w-3.5" /> Workspace Context
              </button>
              <button
                type="button"
                onClick={handleLogout}
                className="press flex w-full items-center gap-2 rounded-lg px-2.5 py-2 text-left text-red-600 hover:bg-red-50"
              >
                <LogOut className="h-3.5 w-3.5" /> Log out
              </button>
            </div>
          )}

          <button
            type="button"
            onClick={() => setProfileOpen((v) => !v)}
            className="press flex w-full items-center gap-2.5 rounded-xl px-2 py-1.5 text-left hover:bg-neutral-100"
          >
            <div className="grid h-8 w-8 shrink-0 place-items-center rounded-full bg-black text-xs font-semibold text-white">
              {initial}
            </div>
            <div className="min-w-0 flex-1">
              <div className="truncate text-xs font-medium text-black">{user.name || "User"}</div>
              <div className="truncate text-[11px] text-neutral-500">{user.email}</div>
            </div>
          </button>
        </div>
      </aside>

      {bannerError && (
        <div className="fixed left-1/2 top-3 z-40 flex -translate-x-1/2 items-center gap-3 rounded-xl border border-neutral-300 bg-white px-4 py-2 text-xs text-black shadow-md">
          <span>{bannerError}</span>
          <button type="button" onClick={() => setBannerError("")} className="font-medium underline">
            Dismiss
          </button>
        </div>
      )}

      {/* Full-width edge-to-edge workspace */}
      <main key={tab} className="animate-fade-in flex min-h-0 flex-1 flex-col bg-white">
        {tab === "chat" && (
          <ChatWorkbench
            chatId={activeChatId}
            dataset={activeDataset}
            secondaryDataset={secondaryDataset}
            availableDatasets={datasets}
            datasetNotices={datasetNotices}
            messages={messages}
            sending={sending}
            mode={mode}
            canExport={Boolean(activeChatId && messages.length > 0)}
            exportBaseUrl={activeChatId ? `${api.exportChatUrl(activeChatId, "md").replace(/\?fmt=md$/, "")}` : null}
            onSend={handleSend}
            onUploadClick={() => fileRef.current?.click()}
            onDropFile={uploadFile}
            onOpenContext={() => setShowContext(true)}
            onToggleMode={() => setMode((m) => (m === "analyst" ? "executive" : "analyst"))}
            onOpenTab={(next) => navigateTab(next)}
            onDetachDataset={() => {
              setActiveDataset(null);
              setSecondaryDataset(null);
              if (fileRef.current) fileRef.current.value = "";
            }}
            onSelectSecondaryDataset={setSecondaryDataset}
            onPinMessage={async (msg) => {
              if (!workspace) return;
              const title = msg.chart?.title || msg.content.slice(0, 72) || "Pinned Insight";
              await api.createPin(workspace.id, {
                title,
                item_type: msg.chart ? "chart" : "table",
                chart: msg.chart,
                table: msg.table,
                source_chat_id: activeChatId,
              });
            }}
            onInspectDataset={async () => {
              if (!activeDataset) return;
              if (!activeDataset.profile) {
                try {
                  const full = await api.getDataset(activeDataset.id);
                  setActiveDataset(full);
                } catch {
                  // fall through with current dataset
                }
              }
              setShowDatasetModal(true);
            }}
          />
        )}
        {tab !== "chat" && !workspace && (
          <div className="flex flex-1 flex-col items-center justify-center gap-3 p-10 text-center">
            <p className="text-sm text-neutral-500">Loading workspace...</p>
            <button
              type="button"
              onClick={loadWorkspaceData}
              className="press rounded-lg border border-neutral-200 px-3.5 py-1.5 text-xs font-medium text-black hover:bg-neutral-100"
            >
              Retry
            </button>
          </div>
        )}
        {tab === "data" && workspace && (
          <DataExplorer
            workspaceId={workspace.id}
            dataset={activeDataset}
            connectors={connectors}
            onUploadClick={() => fileRef.current?.click()}
            onDeleted={(id) => {
              setDatasets((prev) => prev.filter((d) => d.id !== id));
              if (activeDataset?.id === id) setActiveDataset(null);
            }}
            onDatasetCreated={(ds) => {
              setDatasets((prev) => [ds, ...prev.filter((d) => d.id !== ds.id)]);
              setActiveDataset(ds);
            }}
          />
        )}
        {tab === "dashboards" && workspace && (
          <CustomDashboardView workspaceId={workspace.id} />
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

      {sidebarChatMenuId &&
        sidebarChatMenuPos &&
        typeof document !== "undefined" &&
        (() => {
          const targetChat = chats.find((c) => c.id === sidebarChatMenuId);
          if (!targetChat) return null;
          return createPortal(
            <div
              ref={sidebarMenuRef}
              style={{
                position: "fixed",
                left: sidebarChatMenuPos.left,
                top: sidebarChatMenuPos.top,
                bottom: sidebarChatMenuPos.bottom,
              }}
              className={`animate-pop-in z-[80] w-44 rounded-xl border border-neutral-200 bg-white p-1.5 text-xs shadow-xl ${
                sidebarChatMenuPos.openUp ? "origin-bottom-right" : "origin-top-right"
              }`}
              onClick={(e) => e.stopPropagation()}
            >
              <button
                type="button"
                onClick={() => {
                  setSidebarChatMenuPos(null);
                  startRenameChat(targetChat.id, targetChat.title);
                }}
                className="flex w-full items-center gap-2 rounded-lg px-2.5 py-1.5 text-left text-neutral-800 hover:bg-neutral-100"
              >
                <Pencil className="h-3.5 w-3.5" /> Rename
              </button>
              <button
                type="button"
                onClick={async () => {
                  try {
                    const { token } = await api.createShareLink(targetChat.id);
                    const url = `${window.location.origin}/share?token=${encodeURIComponent(token)}`;
                    await navigator.clipboard.writeText(url);
                  } catch (err) {
                    setBannerError(err instanceof Error ? err.message : "Could not create share link.");
                  } finally {
                    setSidebarChatMenuId(null);
                    setSidebarChatMenuPos(null);
                  }
                }}
                className="flex w-full items-center gap-2 rounded-lg px-2.5 py-1.5 text-left text-neutral-800 hover:bg-neutral-100"
              >
                <Share2 className="h-3.5 w-3.5" /> Share link
              </button>
              <a
                href={api.exportChatUrl(targetChat.id, "md")}
                onClick={() => {
                  setSidebarChatMenuId(null);
                  setSidebarChatMenuPos(null);
                }}
                className="flex w-full items-center gap-2 rounded-lg px-2.5 py-1.5 text-left text-neutral-800 hover:bg-neutral-100"
              >
                <Download className="h-3.5 w-3.5" /> Export (.md)
              </a>
              <div className="my-1 h-px bg-neutral-100" />
              <button
                type="button"
                onClick={() => {
                  setSidebarChatMenuId(null);
                  setSidebarChatMenuPos(null);
                  setConfirmTarget({ type: "chat", id: targetChat.id, name: targetChat.title });
                }}
                className="flex w-full items-center gap-2 rounded-lg px-2.5 py-1.5 text-left text-red-600 hover:bg-red-50"
              >
                <Trash2 className="h-3.5 w-3.5" /> Delete
              </button>
            </div>,
            document.body
          );
        })()}

      {showDatasetModal && workspace && activeDataset && (
        <div
          role="dialog"
          aria-modal="true"
          aria-label={`${activeDataset.name} explorer`}
          className="animate-fade-in fixed inset-0 z-[90] flex h-screen w-screen flex-col bg-white"
        >
          <div className="flex shrink-0 items-center justify-between gap-4 border-b border-neutral-200 bg-white px-5 py-3">
            <div className="min-w-0">
              <div className="truncate text-sm font-semibold text-black">{activeDataset.name}</div>
              <div className="text-[11px] text-neutral-500">
                {activeDataset.row_count.toLocaleString()} rows · {activeDataset.column_count} cols ·{" "}
                {activeDataset.file_format.toUpperCase()} · Health {activeDataset.health_score}/100
              </div>
            </div>
            <button
              type="button"
              onClick={() => setShowDatasetModal(false)}
              className="press inline-flex shrink-0 items-center gap-1.5 rounded-lg border border-neutral-200 bg-white px-3 py-1.5 text-xs font-medium text-neutral-800 hover:bg-neutral-100 hover:text-black"
              aria-label="Close dataset view"
            >
              <X className="h-3.5 w-3.5" /> Close
            </button>
          </div>
          <div className="flex min-h-0 flex-1 flex-col overflow-hidden">
            <DataExplorer
              workspaceId={workspace.id}
              dataset={activeDataset}
              connectors={connectors}
              onUploadClick={() => {
                setShowDatasetModal(false);
                fileRef.current?.click();
              }}
              onDeleted={(id) => {
                setDatasets((prev) => prev.filter((d) => d.id !== id));
                if (activeDataset?.id === id) setActiveDataset(null);
                setShowDatasetModal(false);
              }}
              onDatasetCreated={(ds) => {
                setDatasets((prev) => [ds, ...prev.filter((d) => d.id !== ds.id)]);
                setActiveDataset(ds);
              }}
            />
          </div>
        </div>
      )}

      {showContext && workspace && (
        <ContextModal
          workspace={workspace}
          onSaved={(updated) => setWorkspace(updated)}
          onClose={() => setShowContext(false)}
        />
      )}

      {uploading && (
        <div
          role="status"
          aria-live="polite"
          className="pointer-events-none fixed inset-x-0 top-4 z-[105] flex justify-center px-4"
        >
          <div className="animate-pop-in flex max-w-sm items-center gap-2.5 rounded-full border border-neutral-200 bg-white px-4 py-2 text-xs font-medium text-black shadow-lg">
            <span className="flex shrink-0 items-center gap-1">
              <span className="h-1.5 w-1.5 animate-dot-pulse rounded-full bg-black" style={{ animationDelay: "0ms" }} />
              <span className="h-1.5 w-1.5 animate-dot-pulse rounded-full bg-black" style={{ animationDelay: "180ms" }} />
              <span className="h-1.5 w-1.5 animate-dot-pulse rounded-full bg-black" style={{ animationDelay: "360ms" }} />
            </span>
            <span className="truncate">
              Uploading{uploadingName ? ` ${uploadingName}` : "..."}
            </span>
          </div>
        </div>
      )}

      <ConfirmModal
        open={Boolean(confirmTarget)}
        title={confirmTarget?.type === "dataset" ? "Delete dataset?" : "Delete chat?"}
        description={
          confirmTarget?.type === "dataset"
            ? `"${confirmTarget.name}" and its stored Parquet file will be permanently deleted.`
            : `Delete "${confirmTarget?.name}" and all its messages permanently?`
        }
        busy={deletingTarget}
        onConfirm={handleConfirmDelete}
        onCancel={() => setConfirmTarget(null)}
      />

      <SessionTimeoutGuard
        active={Boolean(user)}
        timeoutMinutes={30}
        warningMinutes={2}
        label="session"
        onTimeout={() => {
          setBannerError("You were signed out after 30 minutes of inactivity.");
          handleLogout();
        }}
      />
    </div>
  );
}
