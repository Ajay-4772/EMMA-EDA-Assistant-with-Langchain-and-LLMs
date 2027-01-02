"use client";

import { useEffect, useRef, useState } from "react";
import { Activity, ArrowUp, Building2, Check, Copy, Database, Download, Plus, Upload, X } from "lucide-react";
import type { ChatMessage, Dataset } from "@/types";
import DataTable from "./DataTable";
import EChartView from "./EChartView";
import EmmaLogo from "./EmmaLogo";
import FormattedText from "./FormattedText";
import ProofCard from "./ProofCard";

interface Props {
  chatId: string | null;
  dataset: Dataset | null;
  messages: ChatMessage[];
  sending: boolean;
  mode: "analyst" | "executive";
  canExport: boolean;
  exportBaseUrl: string | null;
  onSend: (text: string) => void;
  onUploadClick: () => void;
  onDropFile: (file: File) => void;
  onOpenContext: () => void;
  onToggleMode: () => void;
  onOpenTab: (tab: "data" | "streams") => void;
  onDetachDataset: () => void;
  onInspectDataset: () => void;
}

export default function ChatWorkbench({
  dataset,
  messages,
  sending,
  mode,
  canExport,
  exportBaseUrl,
  onSend,
  onUploadClick,
  onDropFile,
  onOpenContext,
  onToggleMode,
  onOpenTab,
  onDetachDataset,
  onInspectDataset,
}: Props) {
  const [input, setInput] = useState("");
  const [menuOpen, setMenuOpen] = useState(false);
  const [dragging, setDragging] = useState(false);
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [pendingText, setPendingText] = useState<string | null>(null);
  const menuRef = useRef<HTMLDivElement | null>(null);
  const bottomRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (!sending) setPendingText(null);
  }, [sending]);

  useEffect(() => {
    if (messages.length > 0 || sending) {
      bottomRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
    }
  }, [messages.length, sending, pendingText]);

  useEffect(() => {
    function handleClickOutside(e: MouseEvent) {
      if (menuRef.current && !menuRef.current.contains(e.target as Node)) {
        setMenuOpen(false);
      }
    }
    if (menuOpen) document.addEventListener("mousedown", handleClickOutside);
    return () => document.removeEventListener("mousedown", handleClickOutside);
  }, [menuOpen]);

  function submit(text = input) {
    const trimmed = text.trim();
    if (!trimmed || sending) return;
    setInput("");
    setPendingText(trimmed);
    setMenuOpen(false);
    onSend(trimmed);
  }

  async function copyAnswer(id: string, content: string) {
    await navigator.clipboard.writeText(content);
    setCopiedId(id);
    setTimeout(() => setCopiedId((cur) => (cur === id ? null : cur)), 1500);
  }

  function handleDragOver(e: React.DragEvent) {
    e.preventDefault();
    if (!dragging) setDragging(true);
  }

  function handleDragLeave(e: React.DragEvent) {
    if (e.currentTarget === e.target) setDragging(false);
  }

  function handleDrop(e: React.DragEvent) {
    e.preventDefault();
    setDragging(false);
    const file = e.dataTransfer.files?.[0];
    if (file) onDropFile(file);
  }

  const isEmpty = messages.length === 0 && !pendingText;

  const composer = (
    <div className={`relative z-30 w-full ${isEmpty ? "mx-auto max-w-2xl" : "bg-white px-6 pb-5 pt-2"}`}>
      {dataset && !isEmpty && (
        <div className="mx-auto mb-2 flex max-w-4xl items-center">
          <div className="inline-flex items-center gap-1 rounded-full border border-neutral-200 bg-neutral-50 px-2.5 py-1 text-[11px] text-neutral-700">
            <button
              type="button"
              onClick={onInspectDataset}
              className="inline-flex items-center gap-1.5 hover:text-black"
              title="Open dataset details, EDA, Quality Check & SQL"
            >
              <Database className="h-3 w-3 shrink-0" />
              <span className="max-w-[220px] truncate font-medium text-black underline-offset-2 hover:underline">
                {dataset.name}
              </span>
              <span className="text-neutral-400">· {dataset.row_count.toLocaleString()} rows</span>
            </button>
            <button
              type="button"
              onClick={onDetachDataset}
              aria-label="Detach dataset"
              title="Detach dataset"
              className="ml-0.5 rounded-full p-0.5 text-neutral-400 transition hover:bg-neutral-200 hover:text-black"
            >
              <X className="h-3 w-3" />
            </button>
          </div>
        </div>
      )}
      <div className="mx-auto flex max-w-4xl items-end gap-2 rounded-2xl border border-neutral-200 bg-white p-2 shadow-[0_6px_28px_rgba(0,0,0,0.06)] transition duration-200 focus-within:border-black focus-within:ring-4 focus-within:ring-black/5">
        <div ref={menuRef} className="relative z-40 shrink-0">
          <button
            type="button"
            onClick={() => setMenuOpen((v) => !v)}
            className={`press grid h-9 w-9 place-items-center rounded-xl ${
              menuOpen ? "bg-black text-white shadow-sm" : "bg-neutral-100 text-neutral-700 hover:bg-neutral-200 hover:text-black"
            }`}
            aria-label="Open actions menu"
            aria-expanded={menuOpen}
          >
            <Plus className={`h-4 w-4 transition-transform duration-200 ease-[cubic-bezier(0.22,1,0.36,1)] ${menuOpen ? "rotate-45" : ""}`} />
          </button>

          {menuOpen && (
            <div
              className={`animate-pop-in absolute left-0 z-50 w-56 rounded-xl border border-neutral-200 bg-white p-1.5 text-xs shadow-xl ${
                isEmpty ? "top-12 origin-top-left" : "bottom-12 origin-bottom-left"
              }`}
            >
              <button
                type="button"
                onClick={() => {
                  setMenuOpen(false);
                  onUploadClick();
                }}
                className="flex w-full items-center gap-2.5 rounded-lg px-3 py-2 text-left text-neutral-800 hover:bg-neutral-100"
              >
                <Upload className="h-3.5 w-3.5" /> Upload dataset
              </button>
              <button
                type="button"
                onClick={() => {
                  setMenuOpen(false);
                  onOpenContext();
                }}
                className="flex w-full items-center gap-2.5 rounded-lg px-3 py-2 text-left text-neutral-800 hover:bg-neutral-100"
              >
                <Building2 className="h-3.5 w-3.5" /> Company context
              </button>
              <button
                type="button"
                onClick={() => {
                  setMenuOpen(false);
                  onOpenTab("data");
                }}
                className="flex w-full items-center gap-2.5 rounded-lg px-3 py-2 text-left text-neutral-800 hover:bg-neutral-100"
              >
                <Database className="h-3.5 w-3.5" /> Data Explorer
              </button>
              <button
                type="button"
                onClick={() => {
                  setMenuOpen(false);
                  onOpenTab("streams");
                }}
                className="flex w-full items-center gap-2.5 rounded-lg px-3 py-2 text-left text-neutral-800 hover:bg-neutral-100"
              >
                <Activity className="h-3.5 w-3.5" /> Live Streams
              </button>
              <div className="my-1 h-px bg-neutral-100" />
              <button
                type="button"
                onClick={() => {
                  setMenuOpen(false);
                  onToggleMode();
                }}
                className="flex w-full items-center justify-between rounded-lg px-3 py-2 text-left text-neutral-800 hover:bg-neutral-100"
              >
                <span>Response mode</span>
                <span className="rounded bg-neutral-100 px-1.5 py-0.5 text-[10px] font-medium capitalize text-black">
                  {mode}
                </span>
              </button>
              {canExport && exportBaseUrl && (
                <>
                  <div className="my-1 h-px bg-neutral-100" />
                  <a
                    href={`${exportBaseUrl}?fmt=md`}
                    onClick={() => setMenuOpen(false)}
                    className="flex w-full items-center gap-2.5 rounded-lg px-3 py-1.5 text-left text-neutral-800 hover:bg-neutral-100"
                  >
                    <Download className="h-3.5 w-3.5" /> Export Markdown (.md)
                  </a>
                  <a
                    href={`${exportBaseUrl}?fmt=html`}
                    onClick={() => setMenuOpen(false)}
                    className="flex w-full items-center gap-2.5 rounded-lg px-3 py-1.5 text-left text-neutral-800 hover:bg-neutral-100"
                  >
                    <Download className="h-3.5 w-3.5" /> Export Report (.html)
                  </a>
                  <a
                    href={`${exportBaseUrl}?fmt=json`}
                    onClick={() => setMenuOpen(false)}
                    className="flex w-full items-center gap-2.5 rounded-lg px-3 py-1.5 text-left text-neutral-800 hover:bg-neutral-100"
                  >
                    <Download className="h-3.5 w-3.5" /> Export Data (.json)
                  </a>
                </>
              )}
            </div>
          )}
        </div>

        <textarea
          rows={1}
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey) {
              e.preventDefault();
              submit();
            }
          }}
          placeholder="Message EMMA..."
          className="max-h-40 min-h-[36px] flex-1 resize-none border-0 bg-transparent py-2 text-sm text-black outline-none placeholder:text-neutral-500"
        />
        <button
          type="button"
          disabled={sending || !input.trim()}
          onClick={() => submit()}
          className="group lift grid h-9 w-9 shrink-0 place-items-center rounded-xl bg-black text-white shadow-sm hover:bg-neutral-800 disabled:bg-neutral-200 disabled:text-neutral-400 disabled:shadow-none"
          aria-label="Send message"
        >
          <ArrowUp className="h-4 w-4 transition-transform duration-200 group-hover:-translate-y-0.5" />
        </button>
      </div>
    </div>
  );

  const dropOverlay = dragging && (
    <div className="pointer-events-none fixed inset-0 z-50 flex items-center justify-center bg-white/85 backdrop-blur-sm">
      <div className="animate-pop-in rounded-2xl border-2 border-dashed border-black bg-white px-10 py-8 text-center">
        <Upload className="mx-auto mb-2 h-7 w-7 text-black" />
        <div className="text-sm font-semibold text-black">Drop your dataset to upload</div>
        <div className="mt-1 text-xs text-neutral-500">CSV, TSV, Parquet, JSON, or Excel</div>
      </div>
    </div>
  );

  if (isEmpty) {
    return (
      <div
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        onDrop={handleDrop}
        className="relative flex min-h-0 flex-1 flex-col items-center justify-center bg-white px-6 pb-20"
      >
        {dropOverlay}
        <div className="animate-fade-up mb-5 flex items-center gap-2.5">
          <EmmaLogo size={36} />
          <span className="text-lg font-semibold tracking-tight text-black">EMMA</span>
        </div>
        <h2 className="animate-fade-up text-center text-3xl font-semibold tracking-tight text-black" style={{ animationDelay: "40ms" }}>
          {dataset ? (
            <button
              type="button"
              onClick={onInspectDataset}
              className="hover:underline underline-offset-4"
              title="Click to open dataset details, EDA, Quality Check & SQL"
            >
              {dataset.name}
            </button>
          ) : (
            "Where should we begin?"
          )}
        </h2>
        {dataset && (
          <p className="animate-fade-up mt-2 text-center text-sm text-neutral-500" style={{ animationDelay: "60ms" }}>
            {dataset.row_count.toLocaleString()} rows · Health {dataset.health_score}/100 ·{" "}
            <button
              type="button"
              onClick={onInspectDataset}
              className="font-medium text-black underline underline-offset-2"
            >
              Inspect
            </button>
          </p>
        )}
        <div className="animate-fade-up relative z-30 mt-6 w-full" style={{ animationDelay: "90ms" }}>
          {composer}
        </div>
        <div
          className="animate-fade-up relative z-10 mt-6 flex flex-wrap items-center justify-center gap-2.5 text-xs"
          style={{ animationDelay: "140ms" }}
        >
          <button
            type="button"
            onClick={onUploadClick}
            className="lift inline-flex items-center gap-1.5 rounded-full border border-neutral-200 bg-white px-3.5 py-1.5 font-medium text-neutral-700 shadow-sm hover:border-black hover:bg-black hover:text-white"
          >
            <Upload className="h-3.5 w-3.5" /> Add dataset
          </button>
          <button
            type="button"
            onClick={() => onOpenTab("data")}
            className="lift inline-flex items-center gap-1.5 rounded-full border border-neutral-200 bg-white px-3.5 py-1.5 font-medium text-neutral-700 shadow-sm hover:border-black hover:bg-black hover:text-white"
          >
            <Database className="h-3.5 w-3.5" /> Explorer
          </button>
          <button
            type="button"
            onClick={() => onOpenTab("streams")}
            className="lift inline-flex items-center gap-1.5 rounded-full border border-neutral-200 bg-white px-3.5 py-1.5 font-medium text-neutral-700 shadow-sm hover:border-black hover:bg-black hover:text-white"
          >
            <Activity className="h-3.5 w-3.5" /> Streams
          </button>
          <button
            type="button"
            onClick={onOpenContext}
            className="lift inline-flex items-center gap-1.5 rounded-full border border-neutral-200 bg-white px-3.5 py-1.5 font-medium text-neutral-700 shadow-sm hover:border-black hover:bg-black hover:text-white"
          >
            <Building2 className="h-3.5 w-3.5" /> Context
          </button>
        </div>
      </div>
    );
  }

  return (
    <div
      onDragOver={handleDragOver}
      onDragLeave={handleDragLeave}
      onDrop={handleDrop}
      className="animate-fade-in relative flex min-h-0 flex-1 flex-col bg-white"
    >
      {dropOverlay}
      <div className="flex-1 overflow-y-auto px-6 pb-8 pt-14">
        <div className="mx-auto flex max-w-4xl flex-col gap-6">
          {messages.map((m) => (
            <div key={m.id} className={`animate-fade-up flex ${m.role === "user" ? "justify-end" : "justify-start"}`}>
              {m.role === "user" ? (
                <div className="user-bubble max-w-[78%] rounded-2xl bg-black px-4 py-2.5 text-sm leading-relaxed text-white shadow-sm">
                  <p className="whitespace-pre-wrap">{m.content}</p>
                </div>
              ) : (
                <div className="group w-full max-w-full space-y-2">
                  <div className="flex items-center justify-between">
                    <span className="text-[11px] font-medium text-neutral-400">EMMA · {m.mode}</span>
                    <button
                      type="button"
                      onClick={() => copyAnswer(m.id, m.content)}
                      className="inline-flex items-center gap-1 rounded-md px-1.5 py-0.5 text-[10px] text-neutral-400 opacity-0 transition hover:bg-neutral-100 hover:text-black group-hover:opacity-100"
                    >
                      {copiedId === m.id ? <Check className="h-3 w-3" /> : <Copy className="h-3 w-3" />}
                      {copiedId === m.id ? "Copied" : "Copy"}
                    </button>
                  </div>
                  <FormattedText text={m.content} />
                  {m.chart && <EChartView spec={m.chart} />}
                  {m.table && m.table.length > 0 && <DataTable rows={m.table} />}
                  {m.proof && <ProofCard proof={m.proof} />}
                </div>
              )}
            </div>
          ))}

          {pendingText && (
            <div className="animate-fade-up flex justify-end">
              <div className="user-bubble max-w-[78%] rounded-2xl bg-black px-4 py-2.5 text-sm leading-relaxed text-white shadow-sm">
                <p className="whitespace-pre-wrap">{pendingText}</p>
              </div>
            </div>
          )}

          {sending && (
            <div className="animate-fade-in flex items-center gap-1.5 py-2">
              <span className="h-1.5 w-1.5 animate-dot-pulse rounded-full bg-black" style={{ animationDelay: "0ms" }} />
              <span className="h-1.5 w-1.5 animate-dot-pulse rounded-full bg-black" style={{ animationDelay: "160ms" }} />
              <span className="h-1.5 w-1.5 animate-dot-pulse rounded-full bg-black" style={{ animationDelay: "320ms" }} />
            </div>
          )}
          <div ref={bottomRef} className="h-px w-full" />
        </div>
      </div>

      {composer}
    </div>
  );
}
