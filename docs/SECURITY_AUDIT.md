# EMMA Security Audit (Phase 0 Baseline)

**Audit Date:** 2027-01-02  
**Commit Audited:** `d539d43` (branch `main`)

## Implemented Security Controls (Verified in Code)
- Password hashing via PBKDF2-SHA256 (200,000 iterations, random 16-byte salt, constant-time `hmac.compare_digest`).
- Separate `HttpOnly` cookies for regular users (`emma_session`, `scope: "user"`) and admins (`emma_admin_session`, `scope: "admin"`).
- Optional second-lock `emma_admin_unlock` cookie when `ADMIN_PANEL_PASSWORD` is configured.
- Cryptographic Firebase ID token verification via `google.oauth2.id_token.verify_firebase_token`.
- Fail-safe ephemeral `JWT_SECRET` when unset/placeholder in dev.
- Per-IP sliding-window rate limiter on `/api/auth/login`, `/api/auth/signup`, `/api/auth/firebase`, `/api/admin/login`, `/api/admin/unlock`.
- Security headers (`X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`, `Permissions-Policy`, `X-Request-ID`).
- Ownership filters (`owner_id == current_user.id`) on workspace, dataset, chat, stream, and export endpoints.

## Findings

### SEC-001 — Regex-Only SQL Sandbox Validation (No AST Parser)
- **Current implementation:** `validate_readonly_sql()` in `backend/app/engines/duckdb_engine.py` uses string checks (`--`, `/*`, `;`, first word `SELECT`/`WITH`) plus `FORBIDDEN_SQL_PATTERN` regex.
- **Identified problem:** Regex cannot reliably parse SQL grammar, CTE nesting, quoted identifiers, function calls, DuckDB table-producing functions, system catalog reads (`information_schema`, `duckdb_settings()`, `duckdb_tables()`), or obfuscated expressions.
- **Severity:** **Critical**
- **Recommended solution:** Phase 2 — Add **SQLGlot** AST parsing with strict allowlist of statement/expression types, table reference allowlist (`data` only, plus CTE aliases), blocked system/file/network functions, and mandatory re-validation on repaired SQL.
- **Files/components affected:** `backend/app/engines/duckdb_engine.py`, `backend/requirements.txt`, `backend/app/engines/connectors.py`.
- **Verification method:** Adversarial SQL test suite (direct DDL/DML, nested CTEs, multi-statement, comments, unauthorized table access, file/network functions, unsafe LLM repair).

### SEC-002 — Audit Log Chain Race Condition & No Independent Checkpoint
- **Current implementation:** `backend/app/core/audit.py` reads the latest row (`ORDER BY id DESC LIMIT 1`), computes SHA-256 over a pipe-delimited string (`prev_hash|owner_id|...`), and inserts without a lock. `created_at` and `id` are **not** included in the hash payload. No external/signed checkpoint exists.
- **Identified problem:** (a) Concurrent writes can read the same `prev_hash` and fork/break the chain; (b) pipe-delimited serialization can be ambiguous if fields contain `|`; (c) modifying `created_at` goes undetected; (d) an attacker with full DB write access can truncate tail rows or recompute the entire chain.
- **Severity:** **High**
- **Recommended solution:** Phase 3 — Canonical JSON serialization (`sort_keys=True`), include timestamp/workspace/event metadata, process/DB write lock, and HMAC-signed checkpoint verification. Document same-database hash-chain limitations explicitly.
- **Files/components affected:** `backend/app/core/audit.py`, `backend/app/db/models.py`, `backend/app/routes/admin.py`.
- **Verification method:** Unit tests for modification, deletion, insertion, reordering, truncation, concurrent writes, and checkpoint verification.

### SEC-003 — `audit/verify` Endpoint Exposed to Any Authenticated User
- **Current implementation:** `GET /api/auth/audit/verify` in `backend/app/routes/auth.py` uses `get_current_user`, returning the global audit chain verification status to any logged-in regular user.
- **Identified problem:** Minor information disclosure (total audit entry count & broken ID visible to non-admin users).
- **Severity:** **Low**
- **Recommended solution:** Keep endpoint backward-compatible or restrict sensitive details (`broken_at_id`) to admin endpoint in Phase 3.
- **Files/components affected:** `backend/app/routes/auth.py`.
- **Verification method:** Authorization test confirming appropriate scope.

### SEC-004 — Upload Validation Checks Extension Only (No Magic-Byte / Content Sniffing)
- **Current implementation:** `backend/app/services/data_store.py` validates only `Path(filename).suffix.lower()` against `SUPPORTED_FORMATS` and enforces `max_upload_bytes`.
- **Identified problem:** A binary/executable or malformed file renamed to `.csv` passes upload validation and only fails during DuckDB parsing.
- **Severity:** **Medium**
- **Recommended solution:** Phase 1/5 — Validate Parquet magic bytes (`PAR1`), XLSX/ZIP magic bytes (`PK\x03\x04`), reject null-byte binaries disguised as CSV/TSV/JSON, sanitize filenames against path traversal, and log structured errors.
- **Files/components affected:** `backend/app/services/data_store.py`, `backend/app/routes/datasets.py`.
- **Verification method:** Tests uploading spoofed binary `.csv`, empty files, path-traversal filenames (`../../evil.csv`), and truncated `.parquet`.

### SEC-005 — Webhook Stream Ingest Tokens Stored in Plaintext & Unbounded Payload
- **Current implementation:** `StreamSource.ingest_token` is stored raw in SQLite/Postgres and returned in list/create responses (`streams.py`). `POST /api/streams/{stream_id}/ingest` has no payload size limit or per-stream rate limiter.
- **Identified problem:** DB disclosure exposes active webhook tokens; oversized JSON payloads can exhaust memory or DuckDB disk.
- **Severity:** **Medium**
- **Recommended solution:** Phase 7 — Hash tokens at rest (SHA-256), show raw token once on creation, enforce payload size cap + rate limit on ingest.
- **Files/components affected:** `backend/app/routes/streams.py`, `backend/app/db/models.py`, `backend/app/engines/streaming.py`.
- **Verification method:** Integration tests for invalid token, oversized payload, rate limit, and workspace isolation.

### SEC-006 — Raw Exception Strings Surfaced in HTTP 400 Responses
- **Current implementation:** Several endpoints (`datasets.py`, `chat.py`) return `f"Query failed: {exc}"` or `f"Could not process dataset: {exc}"`.
- **Identified problem:** Internal filesystem paths (e.g., `/app/data/uploads/<uuid>.parquet`) or DuckDB internals may leak to clients.
- **Severity:** **Medium**
- **Recommended solution:** Phase 1/5 — Return sanitized user-facing error messages while logging structured details server-side.
- **Files/components affected:** `backend/app/engines/duckdb_engine.py`, `backend/app/routes/datasets.py`, `backend/app/routes/chat.py`.
- **Verification method:** Tests asserting error responses do not contain server filesystem paths.

### SEC-007 — `export_decision_memo` Fetches `Dataset` by ID Without Explicit `owner_id` Filter
- **Current implementation:** `chat.py` line 204 uses `db.get(Dataset, chat.dataset_id)`. While `chat` itself is verified against `owner_id`, defense-in-depth requires filtering `Dataset` by `owner_id == current_user.id` too.
- **Severity:** **Low**
- **Recommended solution:** Phase 5 — Add explicit `owner_id == current_user.id` predicate on dataset lookup in `export_decision_memo`.
- **Files/components affected:** `backend/app/routes/chat.py`.
- **Verification method:** Cross-tenant export authorization test.
