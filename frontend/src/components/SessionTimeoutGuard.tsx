"use client";

import { useEffect, useRef, useState } from "react";
import { Clock } from "lucide-react";

interface Props {
  active: boolean;
  timeoutMinutes: number;
  warningMinutes?: number;
  label?: string;
  onTimeout: () => void;
}

export default function SessionTimeoutGuard({
  active,
  timeoutMinutes,
  warningMinutes = 2,
  label = "session",
  onTimeout,
}: Props) {
  const [secondsLeft, setSecondsLeft] = useState<number | null>(null);
  const lastActivityRef = useRef<number>(Date.now());
  const onTimeoutRef = useRef(onTimeout);
  onTimeoutRef.current = onTimeout;

  function resetActivity() {
    lastActivityRef.current = Date.now();
    setSecondsLeft(null);
  }

  useEffect(() => {
    if (!active) {
      setSecondsLeft(null);
      return;
    }

    lastActivityRef.current = Date.now();
    const timeoutMs = timeoutMinutes * 60 * 1000;
    const warningMs = warningMinutes * 60 * 1000;

    let throttle = 0;
    function handleActivity() {
      const now = Date.now();
      if (now - throttle < 1000) return;
      throttle = now;
      lastActivityRef.current = now;
      setSecondsLeft((cur) => (cur !== null ? null : cur));
    }

    const events = ["mousemove", "keydown", "click", "scroll", "touchstart"] as const;
    events.forEach((ev) => window.addEventListener(ev, handleActivity, { passive: true }));

    const interval = window.setInterval(() => {
      const remaining = timeoutMs - (Date.now() - lastActivityRef.current);
      if (remaining <= 0) {
        setSecondsLeft(null);
        onTimeoutRef.current();
      } else if (remaining <= warningMs) {
        setSecondsLeft(Math.ceil(remaining / 1000));
      } else {
        setSecondsLeft((cur) => (cur !== null ? null : cur));
      }
    }, 1000);

    return () => {
      events.forEach((ev) => window.removeEventListener(ev, handleActivity));
      window.clearInterval(interval);
    };
  }, [active, timeoutMinutes, warningMinutes]);

  if (!active || secondsLeft === null) return null;

  const mins = Math.floor(secondsLeft / 60);
  const secs = secondsLeft % 60;
  const formatted = `${mins}:${String(secs).padStart(2, "0")}`;

  return (
    <div
      role="alert"
      className="animate-fade-up fixed bottom-4 right-4 z-[60] flex max-w-sm items-center gap-3 rounded-xl border border-neutral-300 bg-white px-4 py-3 text-xs text-black shadow-xl"
    >
      <Clock className="h-4 w-4 shrink-0 text-neutral-600" />
      <div className="min-w-0 flex-1">
        <div className="font-medium">
          Your {label} expires in <span className="font-mono">{formatted}</span>
        </div>
        <div className="text-[11px] text-neutral-500">Auto-logout protects your data when idle.</div>
      </div>
      <button
        type="button"
        onClick={resetActivity}
        className="press shrink-0 rounded-lg bg-black px-2.5 py-1.5 text-[11px] font-medium text-white hover:bg-neutral-800"
      >
        Stay signed in
      </button>
    </div>
  );
}
