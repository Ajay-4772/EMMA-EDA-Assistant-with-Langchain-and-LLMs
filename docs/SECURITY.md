# EMMA Security Model

**Last updated:** 2027-01-02

## Defense-in-Depth Pipeline
```text
User / AI SQL
  -> Comment & single-statement guard
  -> SQLGlot AST parser (duckdb / postgres dialect)
  -> Root allowlist (SELECT / WITH / UNION / INTERSECT / EXCEPT)
  -> Forbidden node & function scan (DDL/DML/IO/network/system catalogs)
  -> CTE-aware table authorization (`data` only for DuckDB uploads)
  -> Resource controls (BoundedSemaphore, timeout + conn.interrupt(), memory_limit)
  -> Isolated disk-backed DuckDB temp DB (`enable_external_access = false`)
  -> Execution Evidence recorded on Proof Card
```

## Authentication & Isolation
- Passwords hashed with **PBKDF2-SHA256** (200,000 iterations, random 16-byte salt, constant-time compare).
- **Strict session cookie isolation:**
  - Public app: `emma_session` (`scope: "user"`), rejects admin emails/roles.
  - Admin portal: `emma_admin_session` (`scope: "admin"`) + optional `emma_admin_unlock` double-lock cookie.
- Firebase Google Auth tokens verified cryptographically via `google.oauth2.id_token.verify_firebase_token`.
- All workspace, dataset, chat, stream, and export endpoints enforce `owner_id == current_user.id`.
- Per-IP sliding-window rate limiting on all auth endpoints (`25/min`) and per-stream webhook ingest (`120/min`, `64 KB` max payload).

## Upload & Error Safety
- Filenames sanitized against path traversal; resolved paths verified inside `uploads_dir`.
- Magic-byte / content verification for Parquet (`PAR1`), XLSX/XLS (ZIP/OLE2), and binary rejection for text formats.
- Server-side errors sanitized so filesystem paths and API keys are never returned to clients.

## Audit Trail Integrity
- Canonical JSON (`v: 2`) SHA-256 hash chaining with process-level write lock (`_audit_lock`).
- Recursive secret redaction (`password`, `secret`, `token`, `api_key`, `authorization`, `credential`, `private_key`).
- HMAC-SHA256 signed checkpoint helpers (`create_audit_checkpoint` / `verify_audit_checkpoint`) for external retention.
- See `docs/KNOWN_LIMITATIONS.md` for same-database hash-chain boundaries.
