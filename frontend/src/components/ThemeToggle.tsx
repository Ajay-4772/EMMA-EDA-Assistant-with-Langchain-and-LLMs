"use client";

import { useEffect, useState } from "react";
import { Moon, Sun } from "lucide-react";

interface Props {
  variant?: "row" | "icon";
  className?: string;
}

export default function ThemeToggle({ variant = "icon", className = "" }: Props) {
  const [dark, setDark] = useState(true);
  const [mounted, setMounted] = useState(false);

  useEffect(() => {
    setMounted(true);
    setDark(document.documentElement.classList.contains("dark"));
  }, []);

  function toggle() {
    const next = !dark;
    setDark(next);
    document.documentElement.classList.toggle("dark", next);
    try {
      localStorage.setItem("emma_theme", next ? "dark" : "light");
    } catch {
      // ignore storage errors
    }
    window.dispatchEvent(new Event("emma-theme-change"));
  }

  if (variant === "row") {
    return (
      <button
        type="button"
        onClick={toggle}
        className={`press flex w-full items-center justify-between rounded-lg px-2.5 py-2 text-left text-neutral-800 hover:bg-neutral-100 ${className}`}
        aria-label={dark ? "Switch to light theme" : "Switch to dark theme"}
      >
        <span className="flex items-center gap-2.5">
          {mounted && dark ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
          <span>Theme</span>
        </span>
        <span className="rounded bg-neutral-100 px-2 py-0.5 text-[11px] font-medium text-black">
          {mounted ? (dark ? "Dark" : "Light") : "Dark"}
        </span>
      </button>
    );
  }

  return (
    <button
      type="button"
      onClick={toggle}
      aria-label={dark ? "Switch to light theme" : "Switch to dark theme"}
      title={dark ? "Light theme" : "Dark theme"}
      className={`press grid h-8 w-8 place-items-center rounded-lg border border-neutral-200 bg-white text-black hover:bg-neutral-100 ${className}`}
    >
      {mounted && dark ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
    </button>
  );
}
