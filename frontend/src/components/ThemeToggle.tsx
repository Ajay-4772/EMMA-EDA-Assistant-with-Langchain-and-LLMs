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
    const isDark = mounted ? dark : true;
    return (
      <button
        type="button"
        role="switch"
        aria-checked={isDark}
        onClick={toggle}
        className={`press flex w-full items-center justify-between rounded-lg px-2.5 py-2 text-left text-neutral-800 hover:bg-neutral-100 ${className}`}
        aria-label={isDark ? "Switch to light theme" : "Switch to dark theme"}
      >
        <span className="flex items-center gap-2.5">
          {isDark ? <Moon className="h-4 w-4" /> : <Sun className="h-4 w-4" />}
          <span>{isDark ? "Dark mode" : "Light mode"}</span>
        </span>
        <span
          className={`toggle-track relative inline-flex h-5 w-9 shrink-0 items-center rounded-full border transition-colors duration-200 ${
            isDark
              ? "border-neutral-500 bg-neutral-600"
              : "border-neutral-300 bg-neutral-200"
          }`}
        >
          <span
            className={`toggle-knob inline-block h-3.5 w-3.5 rounded-full bg-white shadow-sm transition-transform duration-200 ease-[cubic-bezier(0.22,1,0.36,1)] ${
              isDark ? "translate-x-4" : "translate-x-0.5"
            }`}
          />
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
