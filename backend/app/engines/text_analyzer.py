"""Zero-cost Unstructured Log & Text Signal Extractor.

Deterministically parses raw logs, support tickets, or notes into structured
counts, severity distributions, recurring error signatures, and keywords —
ready to be loaded into DuckDB and correlated with business metrics.
"""

import csv
import io
import re
from collections import Counter
from pathlib import Path
from typing import Any

LEVEL_RE = re.compile(r"\b(CRITICAL|FATAL|ERROR|ERR|WARN|WARNING|INFO|DEBUG)\b", re.IGNORECASE)
TS_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?Z?\b")
HEX_ID_RE = re.compile(r"\b[0-9a-f]{8,}\b|\b\d{4,}\b", re.IGNORECASE)
WORD_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9_-]{2,}")

STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
    "have", "has", "had", "not", "but", "can", "will", "into", "out", "our",
    "your", "about", "after", "before", "when", "where", "which", "while",
    "info", "warn", "warning", "error", "debug", "critical", "fatal", "true",
    "false", "null", "none", "line", "file", "http", "https", "com", "org",
}


def _normalize_signature(line: str) -> str:
    cleaned = TS_RE.sub("<TS>", line.strip())
    cleaned = HEX_ID_RE.sub("<ID>", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned[:140]


def analyze_unstructured_text(raw_text: str) -> dict[str, Any]:
    """Extract structured analytics signals from raw logs, tickets, or notes."""
    lines = [ln for ln in raw_text.splitlines()]
    non_empty = [ln.strip() for ln in lines if ln.strip()]

    level_counts: Counter[str] = Counter()
    error_sigs: Counter[str] = Counter()
    sig_samples: dict[str, str] = {}
    keywords: Counter[str] = Counter()
    structured_rows: list[dict[str, Any]] = []

    for ln in non_empty:
        m = LEVEL_RE.search(ln)
        raw_level = m.group(1).upper() if m else "UNSPECIFIED"
        if raw_level == "WARNING":
            level = "WARN"
        elif raw_level == "ERR":
            level = "ERROR"
        elif raw_level == "FATAL":
            level = "CRITICAL"
        else:
            level = raw_level

        level_counts[level] += 1
        sig = _normalize_signature(ln)

        if level in {"ERROR", "CRITICAL", "WARN"}:
            error_sigs[sig] += 1
            sig_samples.setdefault(sig, ln[:180])

        for w in WORD_RE.findall(ln.lower()):
            if w not in STOPWORDS:
                keywords[w] += 1

        structured_rows.append({"level": level, "signature": sig, "message": ln[:300]})

    total_lines = len(lines)
    non_empty_count = len(non_empty)
    error_total = level_counts.get("ERROR", 0) + level_counts.get("CRITICAL", 0)
    warn_total = level_counts.get("WARN", 0)
    error_rate_pct = round((error_total / max(non_empty_count, 1)) * 100, 2)

    top_signatures = [
        {"signature": sig, "count": cnt, "sample": sig_samples[sig]}
        for sig, cnt in error_sigs.most_common(10)
    ]
    top_keywords = [{"keyword": kw, "count": cnt} for kw, cnt in keywords.most_common(15)]

    return {
        "total_lines": total_lines,
        "non_empty_lines": non_empty_count,
        "unique_lines": len(set(non_empty)),
        "error_count": error_total,
        "warn_count": warn_total,
        "error_rate_percent": error_rate_pct,
        "levels": dict(level_counts.most_common()),
        "top_signatures": top_signatures,
        "top_keywords": top_keywords,
        "structured_rows": structured_rows,
    }


def save_structured_rows_csv(rows: list[dict[str, Any]], dest: Path) -> None:
    """Persist extracted log rows as a CSV dataset so DuckDB can query/chart them."""
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=["level", "signature", "message"], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    dest.write_text(buf.getvalue(), encoding="utf-8", newline="\n")
