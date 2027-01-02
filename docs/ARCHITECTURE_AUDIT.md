# EMMA Architecture Audit (Phase 0 Baseline)

**Audit Date:** 2027-01-02  
**Commit Audited:** `d539d43` (branch `main`)  
**Scope:** Backend (`backend/app/`), Frontend (`frontend/src/`), CI (`.github/workflows/ci.yml`), Docker (`docker-compose.yml`).

## System Architecture Overview

- **Backend:** FastAPI (Python 3.13) + SQLAlchemy 2.0 (SQLite local/tests, Neon PostgreSQL in production) + DuckDB 1.2+ (out-of-core analytical engine).
- **Frontend:** Next.js 14.2.35 App Router + React + Tailwind CSS + Apache ECharts. Separate admin surface via `middleware.ts` and `emma-admin*` hostname rewrite.
- **Auth:** PBKDF2-SHA256 passwords, HS256 JWTs stored in `HttpOnly` cookies, strictly isolated `emma_session` (`scope: "user"`) and `emma_admin_session` (`scope: "admin"`), optional `emma_admin_unlock` double-lock cookie, Firebase Google Auth verified via `google.oauth2.id_token.verify_firebase_token`.
- **LLM Router:** Priority chain `gemini` (`google-genai`) → `groq` (REST) → `ollama` (local REST).
- **Storage:** Local disk with automatic DuckDB ZSTD Parquet compression (`optimize_to_parquet`). Cloud storage providers (`cloudflare_r2`, `backblaze_b2`, `supabase_storage`) are env-gated status stubs — **not yet wired for remote upload/download**.
- **Streaming:** Per-stream DuckDB file + in-process `asyncio.Queue` SSE hub (`StreamHub`).

## Findings

### ARCH-001 — Hardcoded DuckDB Resource Limits & No Timeout/Concurrency Controls
- **Current implementation:** `duckdb_engine.py` hardcodes `SET threads = 2` and `SET memory_limit = '512MB'` on every connection. `settings.query_timeout_seconds` exists in `config.py` (`10s` default) but is **never enforced** on DuckDB queries. No semaphore caps concurrent DuckDB executions. No `conn.interrupt()` cancellation exists.
- **Identified problem:** A slow cartesian join or burst of concurrent requests can starve CPU/RAM on small free-tier containers (e.g., Render 512 MB RAM) and hang workers indefinitely.
- **Severity:** **High**
- **Recommended solution:** Add configurable `DUCKDB_MEMORY_LIMIT`, `DUCKDB_THREADS`, `DUCKDB_MAX_CONCURRENCY`, and `QUERY_TIMEOUT_SECONDS` in `config.py`; enforce a threading semaphore + watchdog timer invoking `conn.interrupt()`; configure `temp_directory` with automatic cleanup; add structured logging.
- **Files/components affected:** `backend/app/config.py`, `backend/app/engines/duckdb_engine.py`, `backend/app/routes/datasets.py`.
- **Verification method:** Automated tests in `backend/tests/test_duckdb_hardening.py` covering timeout enforcement, concurrency throttling, memory configuration, malformed uploads, and cleanup.

### ARCH-002 — DuckDB Loads Full Dataset Into `:memory:` Table Before Every Query
- **Current implementation:** `execute_sandboxed_query()`, `profile_and_scan_gaps()`, and `run_instant_eda()` each call `_load_file_into_connection()` which runs `CREATE TABLE data AS SELECT * FROM ...` in `:memory:` on **every** query/EDA call.
- **Identified problem:** For large Parquet/CSV files, copying the entire dataset into an in-memory DuckDB table defeats out-of-core execution and spikes memory usage.
- **Severity:** **High**
- **Recommended solution:** Replace `:memory:` with a scoped temporary disk-backed DuckDB file (`work.duckdb` inside `tempfile.TemporaryDirectory`) so DuckDB streams/spills out-of-core under `memory_limit`, while `SET enable_external_access = false` stays 100% enforced before any user/LLM query executes (a lazy `VIEW` cannot be read once `enable_external_access = false` is enabled). Guarantee temp directory cleanup in `finally`.
- **Files/components affected:** `backend/app/engines/duckdb_engine.py`.
- **Verification method:** Verify `CREATE VIEW` path works for CSV/TSV/Parquet/JSON/JSONL with `enable_external_access = false` enforced after view creation, and test large repetitive datasets + cross-dataset isolation.

### ARCH-003 — Cloud Storage Router Is Metadata-Only
- **Current implementation:** `storage_router.py` reports `connected` / `not_connected` based on env vars for R2/B2/Supabase, and implements local ZSTD Parquet compression. Remote S3/object upload & download clients are **not implemented**.
- **Identified problem:** Connecting R2/B2/Supabase env vars will display `connected` in the Admin Panel without actually transferring objects to those buckets.
- **Severity:** **Medium**
- **Recommended solution:** Document clearly as metadata/readiness status until actual S3-compatible upload/download adapters are implemented in a later phase.
- **Files/components affected:** `backend/app/engines/storage_router.py`, `README.md`.
- **Verification method:** Code review + admin UI copy accuracy.

### ARCH-004 — LLM Router Lacks Retry/Backoff, Health Circuit-Breaking, & Schema Validation
- **Current implementation:** `backend/app/llm/router.py` performs single attempts per provider with no exponential backoff on transient `429`/timeout errors, no per-provider cooldown/health tracking, and `_extract_json` only validates that the output is a `dict`.
- **Identified problem:** Brief free-tier rate limits trigger unnecessary fallbacks or hard failures; malformed `chart_spec` or non-string `assumptions`/`followups` can propagate into downstream logic.
- **Severity:** **Medium**
- **Recommended solution:** Add bounded retries with exponential backoff for retryable errors (`429`, `503`, timeouts), Pydantic schema validation for LLM analysis plans, and transparency fields in Proof Cards (Phase 4).
- **Files/components affected:** `backend/app/llm/router.py`, `backend/app/services/analyst.py`.
- **Verification method:** Unit tests with mocked HTTP `429`, `400`, timeout, and malformed JSON responses.

### ARCH-005 — In-Process SSE Hub & Cache Are Single-Worker Only
- **Current implementation:** `StreamHub`, `TTLCache`, `TelemetryStore`, and `SlidingWindowRateLimiter` all live in Python process memory.
- **Identified problem:** Multi-worker deployments (`uvicorn --workers > 1`) would not share SSE subscribers, rate limits, or cache entries. Acceptable for single-worker $0 deployments, but must be documented explicitly.
- **Severity:** **Low**
- **Recommended solution:** Keep zero-infra design for free tier; document single-worker assumption in `docs/KNOWN_LIMITATIONS.md` (Phase 12).
- **Files/components affected:** `backend/app/engines/streaming.py`, `backend/app/core/cache.py`, `backend/app/core/telemetry.py`.
- **Verification method:** Architectural review + documentation.

### ARCH-006 — Proof Card Missing Execution Metadata & Lineage
- **Current implementation:** `analyst.py` records `source`, `sql`, `row_count`, `total_dataset_rows`, `truncated`, `warnings`, `assumptions`, `provider`, `model`, `mode`. Missing: `execution_ms`, `executed_at`, `dataset_id`, `dataset_sha256`, `exact_vs_estimated`, `referenced_columns`, `question`.
- **Identified problem:** Analysts cannot distinguish exact full-scan calculations from truncated/estimated results or trace column lineage directly from a Proof Card.
- **Severity:** **Medium**
- **Recommended solution:** Extend Proof Card schema in Phase 9 while keeping backward compatibility with stored messages.
- **Files/components affected:** `backend/app/services/analyst.py`, `frontend/src/components/ProofCard.tsx`, `frontend/src/types/index.ts`.
- **Verification method:** Backend API contract test + frontend type-check.
