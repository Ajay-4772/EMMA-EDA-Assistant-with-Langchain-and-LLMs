# EMMA v3 — Free, Open-Source AI Data Analytics Workbench

A rebuilt, **zero-cost-to-run ($0)** analytics workbench for data analysts and analytics teams.

## Stack (100% Free & Open-Source)

- **Backend**: FastAPI (Python 3.11+) + SQLAlchemy 2.0 (SQLite local default, PostgreSQL-ready via `DATABASE_URL`)
- **Analytics Engine**: **DuckDB** (out-of-core CSV, TSV, Parquet, JSON/JSONL, and Excel — no Pandas-in-RAM bottleneck)
- **Big Data Connectors**: Unified read-only SQL pushdown adapter catalog (`PostgreSQL`, `ClickHouse`, `BigQuery`, `Snowflake`, `Kafka/Redpanda` stubs ready to activate later)
- **Streaming Engine**: Free webhook ingest → DuckDB rolling windows + live SSE feed + z-score anomaly alerts
- **LLM Router ($0)**: Priority fallback across **Google Gemini free tier** (`google-genai`), **Groq free tier**, and **Ollama** (local offline)
- **Frontend**: Next.js 14 (App Router, TypeScript) + Tailwind CSS + **Apache ECharts** + **TanStack Table**
- **Security**: Read-only DuckDB SQL sandbox (`enable_external_access = false`), `HttpOnly` cookie sessions, PBKDF2-SHA256 passwords, strict tenant scoping, and SHA-256 hash-chained audit logs

## Quick Start

### 1. Backend
```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```
EMMA automatically reads your root `.env` (`GEMINI_API_KEY`, `GROQ_API_KEY`, or local `OLLAMA_URL`).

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

## Key Features

- **Company Context & KPI Glossary ("Semantic Brain")**: Define company overview, goals, fiscal year, KPIs, and column glossary — injected into every analysis.
- **Verifiable Proof Cards**: Every chat response persists its table, ECharts chart, executed DuckDB SQL, row counts, data quality caveats, and assumptions.
- **Analyst vs. Executive View**: Switch framing between statistical rigor and decision-ready takeaways.
- **Automated Gap Scanner**: Flags missingness, duplicates, constant columns, and IQR outliers on upload.
- **Live Streaming Monitor**: Create a webhook stream, push JSON events via `curl`/apps, watch rolling window stats and anomaly alerts live over SSE.
