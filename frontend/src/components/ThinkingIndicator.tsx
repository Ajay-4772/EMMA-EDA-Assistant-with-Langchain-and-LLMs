"use client";

import { useEffect, useState } from "react";
import { ChevronRight } from "lucide-react";

const DATASET_STEPS = [
  "Reading dataset schema & context",
  "Generating read-only DuckDB SQL",
  "Running analytical query",
  "Checking quality caveats & formatting",
];

const GENERAL_STEPS = [
  "Reviewing workspace context",
  "Structuring analytical response",
  "Refining takeaways",
];

export default function ThinkingIndicator({ hasDataset }: { hasDataset: boolean }) {
  const [elapsed, setElapsed] = useState(0);
  const [open, setOpen] = useState(false);

  const steps = hasDataset ? DATASET_STEPS : GENERAL_STEPS;
  const activeStep = Math.min(Math.floor(elapsed / 2), steps.length - 1);

  useEffect(() => {
    const start = Date.now();
    const id = window.setInterval(() => {
      setElapsed(Math.floor((Date.now() - start) / 1000));
    }, 500);
    return () => window.clearInterval(id);
  }, []);

  const currentLabel =
    activeStep === 0
      ? "Analyzing"
      : activeStep === 1
        ? hasDataset
          ? "Writing SQL"
          : "Thinking"
        : activeStep === 2
          ? "Computing"
          : "Finalizing";

  return (
    <div className="animate-fade-in py-1.5 text-xs">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        className="inline-flex items-center gap-2 rounded-md py-1 text-neutral-500 transition hover:text-black"
        aria-expanded={open}
      >
        <span className="inline-flex items-center gap-1">
          <span className="h-1.5 w-1.5 animate-dot-pulse rounded-full bg-orange-400" style={{ animationDelay: "0ms" }} />
          <span className="h-1.5 w-1.5 animate-dot-pulse rounded-full bg-orange-400" style={{ animationDelay: "180ms" }} />
          <span className="h-1.5 w-1.5 animate-dot-pulse rounded-full bg-orange-400" style={{ animationDelay: "360ms" }} />
        </span>
        <span className="font-medium">
          {currentLabel}
          {elapsed > 0 ? ` ${elapsed}s` : ""}
        </span>
        <ChevronRight className={`h-3.5 w-3.5 transition-transform duration-200 ${open ? "rotate-90" : ""}`} />
      </button>

      {open && (
        <div className="animate-fade-in mt-1.5 space-y-1 rounded-xl border border-neutral-200 bg-neutral-50 p-3 text-[11px]">
          {steps.map((label, idx) => (
            <div
              key={label}
              className={`flex items-center justify-between gap-2 py-0.5 ${
                idx < activeStep
                  ? "text-neutral-400 line-through"
                  : idx === activeStep
                    ? "font-medium text-black"
                    : "text-neutral-400"
              }`}
            >
              <span>{label}</span>
              {idx === activeStep && (
                <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-orange-400" />
              )}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
