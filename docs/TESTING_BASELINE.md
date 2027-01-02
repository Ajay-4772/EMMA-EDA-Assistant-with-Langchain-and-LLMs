# EMMA Testing Baseline (Phase 0)

**Recorded:** 2027-01-02  
**Commit:** `d539d43` (branch `main`)  
**Environment:** Windows, Python 3.13.14 (`backend/.venv`), Node/Next.js 14.2.35, Docker 29.7.2 / Docker Compose v5.4.0.

## Actual Executed Baseline Checks

### 1. Backend Test Suite (`pytest -v`)
- **Command:** `.\.venv\Scripts\python.exe -m pytest -v` (in `backend/`)
- **Database:** Isolated temporary SQLite DB via `backend/tests/conftest.py` (never touches Neon Postgres).
- **Result:** **16 passed, 0 failed** in **35.56s**.
- **Tests executed:**
  1. `test_sql_sandbox_blocks_dangerous_queries`
  2. `test_duckdb_profile_and_gap_scanner`
  3. `test_password_hashing`
  4. `test_audit_log_hash_chain_detects_tampering`
  5. `test_streaming_window_and_anomaly_detection`
  6. `test_cross_tenant_isolation_and_upload`
  7. `test_decision_memo_export_and_chat_delete_isolation`
  8. `test_postgres_connector_rejects_bad_urls_and_unsafe_sql`
  9. `test_unstructured_log_analysis_and_isolation`
  10. `test_instant_eda_report_and_isolation`
  11. `test_audit_verify_endpoint`
  12. `test_telemetry_security_headers_and_multiformat_exports`
  13. `test_request_id_cache_and_firebase_failsafe`
  14. `test_auto_parquet_compression_and_storage_providers`
  15. `test_admin_panel_rbac_and_user_management`
  16. `test_admin_panel_password_double_lock`

### 2. Frontend Type-Check & Production Build
- **Command:** `npx tsc --noEmit; npm run build` (in `frontend/`)
- **Result:** **Exit code 0** — compiled cleanly with zero TypeScript or webpack errors.
- **Bundle output:**
  - `/` (static): `407 kB` (`494 kB` First Load JS)
  - `/admin` (static): `16.8 kB` (`104 kB` First Load JS)
  - `/_not-found`: `873 B` (`88.2 kB` First Load JS)
  - Middleware: `26.8 kB`

### 3. Docker Environment Check
- **Command:** `docker --version; docker compose version`
- **Result:** `Docker version 29.7.2`, `Docker Compose version v5.4.0` installed. Full `docker compose up --build` startup test was **not** executed during baseline to avoid altering running services/ports; scheduled for Phase 11 validation.

## Known Test Gaps (Baseline)
- No tests for DuckDB query timeout / cancellation / concurrency throttling.
- No tests for malformed / spoofed binary / bad-encoding file uploads.
- No adversarial SQL AST tests (CTEs, nested functions, system catalogs, obfuscation).
- No audit log concurrency, reordering, truncation, or checkpoint tests.
- No mocked LLM router retry/backoff/schema-validation tests.
- No frontend automated component/unit tests (only `tsc --noEmit` + `next build`).
