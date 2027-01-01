# EMMA v3 — Free, Open-Source AI Data Analytics Workbench

A minimal, **zero-cost-to-run ($0)** analytics workbench for data analysts and analytics teams.

## Features

- **Minimal Chat Interface**: Clean white & black UI, centered composer on new chats (docks to bottom during conversation), `+` action menu, interactive slide-out drawer, profile popover, and clean compact Login/Sign up card.
- **Out-of-Core DuckDB Engine**: Upload CSV, TSV, Parquet, JSON/JSONL, and Excel files — runs vectorized SQL in a strict read-only sandbox (`enable_external_access = false`, `SELECT`/`WITH`-only guard, row cap).
- **1-Click Instant EDA (0 AI tokens)**: Deterministic DuckDB summary stats (min/max/mean/median/p95/stddev), top categorical breakdowns, and Pearson correlation pairs.
- **Automated Gap Scanner**: Detects high missingness, duplicate rows, constant columns, and IQR outliers on every upload.
- **Company & Domain Context ("Semantic Brain")**: Define company overview, goals, fiscal year, KPIs, and column glossary — injected into every analysis.
- **Verifiable Proof Cards**: Every AI answer persists its table, **Apache ECharts** chart, executed SQL, row counts, data quality caveats, and assumptions.
- **Analyst vs. Executive View**: Switch framing between statistical precision and decision-ready takeaways.
- **Exportable Decision Memos**: Download any conversation as a reproducible Markdown report (`GET /api/chats/{chat_id}/export`).
- **Live Streaming Monitor**: Free webhook ingest → DuckDB rolling windows + SSE live feed + z-score anomaly detection + **Investigate in Chat** bridge.
- **Read-Only PostgreSQL Connector**: Test connection, list tables, and run read-only SQL pushdown directly against any PostgreSQL database (credentials stay in memory only).
- **Unstructured Log & Text Extractor**: Paste server logs, tickets, or notes to extract severity levels, normalized error signatures, and keywords saved straight into DuckDB.
- **Free LLM Router ($0)**: Priority fallback across **Google Gemini free tier** (`google-genai`), **Groq free tier**, and **Ollama** (local offline).
- **Security**: `HttpOnly` cookie sessions, PBKDF2-SHA256 password hashing, fail-safe `JWT_SECRET`, strict cross-tenant ownership isolation, and SHA-256 hash-chained audit logs.

## Quick Start

### 1. Backend
```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```
EMMA automatically loads `.env` (`GEMINI_API_KEY`, `GROQ_API_KEY`, or local `OLLAMA_URL`) with UTF-8 / UTF-16 auto-detection.

### 2. Frontend
```powershell
cd frontend
npm install
npm run dev
```
Open `http://localhost:3000`.

### 3. Tests
```powershell
cd backend
pytest -v
```

### 4. One-Command Docker Run ($0 self-hosted)
```powershell
docker compose up --build
```
GitHub Actions CI (`.github/workflows/ci.yml`) automatically runs `pytest -v`, `npx tsc --noEmit`, and `npm run build` on every push and pull request to `main`.

## Connector Catalog
| Connector | Cost Tier | Status |
|---|---|---|
| Local Files (DuckDB) | Free ($0) | Ready |
| Live Event Stream (Webhook + SSE) | Free ($0) | Ready |
| PostgreSQL (read-only pushdown) | Free / Self-hosted | Ready (`pip install psycopg2-binary`) |
| ClickHouse / BigQuery / Snowflake / Kafka | Free or BYO | Adapter Interface |
