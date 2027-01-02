# EMMA v3 — Evidence-Driven AI Data Analytics Workbench

**AI interprets. DuckDB calculates. Evidence verifies. Security protects.**

A minimal, **zero-cost-to-run ($0)** analytics workbench built with FastAPI, DuckDB, SQLGlot, Next.js 14, Apache ECharts, Neon PostgreSQL, Cloudflare R2 + Backblaze B2, and Firebase Auth.

## Live Deployments
- **App**: https://emmassistant.vercel.app
- **Admin Portal**: https://emma-admin-8838.vercel.app
- **Backend API**: https://emma-backend-pcr0.onrender.com (`/health` · `/ready`)

## Architecture
```mermaid
flowchart LR
  U["User / Browser"] --> FE["Next.js 14 + ECharts (Vercel)"]
  FE -->|"HttpOnly Cookies"| API["FastAPI Backend (Render)"]
  API --> SQL["SQLGlot AST Validator"]
  SQL --> DDB["Sandboxed DuckDB Engine"]
  API --> LLM["LLM Router (Gemini -> Groq -> Ollama)"]
  API --> DB["Neon PostgreSQL / SQLite"]
  API --> OBJ["Cloudflare R2 -> Backblaze B2 Failover"]
  API --> AUD["SHA-256 Hash-Chained Audit Log"]
```

## Core Capabilities
- **Evidence-Driven AI Chat**: Ask questions in plain English—EMMA translates intent to read-only SQL, runs deterministic calculations in DuckDB, and attaches a collapsible **Execution flow** proof card (SQL, row count, latency, warnings, provider/model).
- **Multi-Dataset Joins & Comparison**: Attach a second dataset directly in chat (`+ Compare dataset`) to run safe cross-table SQL (`JOIN`, `UNION ALL`, aggregate comparisons across `data` and `data_2`).
- **1-Click Dataset → Executive Dashboard**: Deterministically converts any dataset (zero LLM tokens) into KPI cards, up to 4 auto-selected ECharts charts, key takeaways, and a column summary table—exportable as **Interactive HTML**, **Print / Save PDF**, **BI-ready CSV** (Excel / Power BI / Tableau), **JSON Spec**, and **Slide Summary**.
- **Custom KPI Dashboards**: Pin charts or tables from any chat message onto your saved workspace **Dashboards** tab with one click, ready for stakeholder presentations and PDF printing.
- **Shareable Read-Only Reports (`/share`)**: Generate 7-day HMAC-SHA256 signed report links that anyone can view and print—internal proof SQL, hashes, and tenant identifiers are stripped automatically.
- **Automated Quality Alerts & Gap Scanner**: Profiles every upload (missing values, duplicates, constant columns, IQR outliers), tracks historical quality baselines (`quality_alerts`), detects health-score regressions, and supports workspace-wide quality scans.
- **Full-Screen Data Explorer**: Inspect column stats, preview rows, run 1-click EDA & Quality Checks, execute sandboxed custom SQL, connect read-only PostgreSQL databases, or parse unstructured logs into DuckDB tables.
- **Live Streaming Monitor**: Webhook ingestion into rolling DuckDB windows with SSE live updates, z-score (`|z| >= 2.5`) anomaly alerts, and an **Investigate in Chat** bridge.
- **Isolated Admin Portal**: Dedicated admin authentication (`emma_admin_session`), RBAC user management, audit-chain integrity check, telemetry/cache stats, and live pooled R2/B2 storage status.
- **Adaptive Light & Dark Theme**: Follows OS/system default before sign-in; smooth **Appearance** sun/moon toggle available after login.

## Security & Reliability
- **SQL Defense-in-Depth**: SQLGlot AST parser allows only single read-only `SELECT`/`WITH` statements against authorized tables, blocking DDL/DML, comments, file/network functions, and system catalogs, paired with `SET enable_external_access = false`, memory/thread limits, concurrency semaphores, and query timeouts.
- **Strict Session & Tenant Isolation**: `HttpOnly; Secure; SameSite=None` cookies with matching deletion attributes on logout, separate user vs. admin cookie scopes, PBKDF2-SHA256 password hashing, proxy-aware (`X-Forwarded-For`) auth rate limiting, and owner checks on every resource endpoint.
- **Tamper-Evident Audit Trail**: Canonical SHA-256 hash-chained audit logs with secret redaction and HMAC checkpoints.
- **Object Storage & Deduplication**: SHA-256 upload deduplication, auto-Parquet compression, Cloudflare R2 primary storage with Backblaze B2 automatic failover.
- **Observability & Container Hardening**: `/health` liveness and `/ready` DB readiness probes, HSTS/security headers, global safe 500 error handler, non-root `Dockerfile` with `HEALTHCHECK`, and **Alembic** migrations (`0001_initial_schema` → `0002_alerts_and_pinned`).

## Quick Start

### 1. Backend
```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

### 2. Frontend
```powershell
cd frontend
npm install
npm run dev
```
Open `http://localhost:3000`.

### 3. Tests & CI
```powershell
cd backend
pytest -v
```
- **Backend tests**: **89 passed, 0 warnings** (covers SQL injection, tenant isolation, audit integrity, DuckDB limits, R2/B2 failover, Alembic roundtrip, share links, dashboard exports, multi-dataset joins, quality regression alerts, and pinned dashboards).
- **CI**: GitHub Actions (`.github/workflows/ci.yml`) runs Python compile check, `pytest -v`, `npx tsc --noEmit`, and `npm run build` on every push and PR to `main`.

### 4. Database Migrations (Alembic)
```powershell
cd backend
# New database
alembic upgrade head
# Existing production database (stamp baseline once without altering data)
alembic stamp head
```

### 5. Docker
```powershell
docker compose up --build
```
