# EMMA Implementation Roadmap

Based on the Phase 0 baseline audit (`docs/ARCHITECTURE_AUDIT.md`, `docs/SECURITY_AUDIT.md`, `docs/TESTING_BASELINE.md`).  
Work proceeds incrementally; each phase is verified with targeted and regression tests before advancing.

| Phase | Title | Key Deliverables | Priority | Status |
|---|---|---|---|---|
| **0** | Repository Discovery & Baseline Audit | Audit docs, baseline pytest / tsc / build / Docker inventory | Critical | **Done** |
| **1** | DuckDB Engine Hardening | Configurable memory/threads/timeout/concurrency limits, query cancellation (`interrupt()`), disk-backed temp DuckDB execution (`enable_external_access = false`), magic-byte/content upload validation, path traversal sanitization, sanitized HTTP errors, structured logging | High | **Done** |
| **2** | SQL Security & AST Validation | **SQLGlot** AST parser (`sql_validator.py`), strict table/function/expression allowlist, system catalog block, CTE lineage extraction, 39 adversarial SQL tests | Critical | **Done** |
| **3** | Audit Log Integrity | Canonical JSON v2 hashing (v1 backward-compat), process-level write lock, sensitive-key redaction, HMAC-signed checkpoints & tamper/concurrency tests | High | **Done** |
| **4** | LLM Router & AI Reliability | Bounded retry/backoff on retryable errors, per-provider cooldown health tracking, secret redaction, strict Pydantic schemas (`ChartSpecModel`, `DatasetAnalysisPlan`), SQL re-validation after repair | High | **Done** |
| **5** | Data Privacy & Workspace Isolation | Explicit `owner_id` check on export dataset lookup, sanitized chat/dataset error messages, non-sensitive summary on user `audit/verify`, secret redaction tests | High | **Done** |
| **6** | PostgreSQL Connector Hardening | Connection-level `default_transaction_read_only=on`, `statement_timeout`, `public` schema scoping, credential redaction in `__repr__`, SQLGlot AST guard (`dialect="postgres"`) | Medium | **Done** |
| **7** | Real-Time Streaming Improvements | 64 KB payload limit (`413`), per-stream ingest rate limiter (`429`), SSE sequence `id:` + keepalive heartbeats, conservative anomaly detection (`min_samples=5`, zero-variance guard, baseline stats) | Medium | **Done** |
| **8** | Data Quality & Analytics | Deterministic DuckDB Instant EDA & Gap Scanner; exact vs. truncated flag surfaced in Proof Card | Medium | **Done** |
| **9** | Data Lineage & Proof Cards | `Execution Evidence` card with `dataset_id`, `dataset_sha256`, `execution_ms`, `executed_at`, `exact`/`truncated`, and SQLGlot-extracted `referenced_columns` lineage | Medium | **Done** |
| **10** | Automated Monitoring | Lightweight deterministic `POST /api/datasets/{id}/quality-check` threshold endpoint (0 AI tokens, cron/UI ready, audited) | Low | **Done** |
| **11** | Testing & CI/CD | 74 passing backend pytest tests, frontend `tsc --noEmit` + `next build`, GitHub Actions CI | High | **Done** |
| **12** | Documentation & Release Readiness | `ARCHITECTURE_AUDIT.md`, `SECURITY_AUDIT.md`, `TESTING_BASELINE.md`, `KNOWN_LIMITATIONS.md`, `SECURITY.md`, `IMPLEMENTATION_ROADMAP.md` | Medium | **Done** |

## Recommended Implementation Order
1. **Phase 1** (DuckDB hardening — resource safety & lazy out-of-core execution)
2. **Phase 2** (SQLGlot AST security — closes highest severity finding **SEC-001**)
3. **Phase 3** (Audit log canonicalization, locking & checkpoints — closes **SEC-002**)
4. **Phase 4** (LLM router retries, schema validation & provenance)
5. **Phase 5** (Cross-tenant privacy hardening & error redaction)
6. **Phases 6–12** incrementally afterward.
