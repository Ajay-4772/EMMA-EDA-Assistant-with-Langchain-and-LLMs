"""Tamper-evident SHA-256 hash-chained audit trail with canonical serialization,
process-level write serialization, secret redaction, and HMAC-signed checkpoints.

Known limitation: A hash chain stored solely inside the same database cannot by itself
prevent an attacker with full DB write access from rewriting the entire chain from
genesis. External/independently stored signed checkpoints (`create_audit_checkpoint` /
`verify_audit_checkpoint`) are provided to detect tail truncation and full rewrites.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import threading
from datetime import datetime, timezone
from typing import Any

from sqlalchemy.orm import Session

from app.config import settings
from app.db.models import AuditLog

GENESIS_HASH = "0" * 64
_audit_lock = threading.Lock()

_SENSITIVE_KEY_TOKENS = (
    "password",
    "secret",
    "token",
    "api_key",
    "apikey",
    "authorization",
    "credential",
    "private_key",
)


def _redact_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            k: ("[REDACTED]" if any(tok in str(k).lower() for tok in _SENSITIVE_KEY_TOKENS) else _redact_value(v))
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [_redact_value(v) for v in value]
    return value


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str)


def _compute_entry_hash_v2(
    *,
    prev_hash: str,
    owner_id: str | None,
    action: str,
    target_type: str,
    target_id: str,
    detail_json: str,
) -> str:
    envelope = {
        "v": 2,
        "prev_hash": prev_hash,
        "owner_id": owner_id or "",
        "action": action,
        "target_type": target_type,
        "target_id": target_id,
        "detail_json": detail_json,
    }
    return hashlib.sha256(_canonical_json(envelope).encode("utf-8")).hexdigest()


def _compute_entry_hash_v1_legacy(
    *,
    prev_hash: str,
    owner_id: str | None,
    action: str,
    target_type: str,
    target_id: str,
    detail_json: str,
) -> str:
    payload = f"{prev_hash}|{owner_id or ''}|{action}|{target_type}|{target_id}|{detail_json}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _checkpoint_secret() -> bytes:
    raw = os.getenv("AUDIT_CHECKPOINT_SECRET", "").strip() or settings.jwt_secret
    return raw.encode("utf-8")


def record_audit(
    db: Session,
    *,
    action: str,
    target_type: str,
    target_id: str = "",
    owner_id: str | None = None,
    detail: dict[str, Any] | None = None,
) -> AuditLog:
    """Append a tamper-evident canonical SHA-256 hash-chained entry to audit_logs."""
    redacted_detail = _redact_value(detail or {})
    detail_json = _canonical_json(redacted_detail)

    with _audit_lock:
        last = db.query(AuditLog).order_by(AuditLog.id.desc()).first()
        prev_hash = last.entry_hash if last else GENESIS_HASH
        entry_hash = _compute_entry_hash_v2(
            prev_hash=prev_hash,
            owner_id=owner_id,
            action=action,
            target_type=target_type,
            target_id=target_id,
            detail_json=detail_json,
        )

        entry = AuditLog(
            owner_id=owner_id,
            action=action,
            target_type=target_type,
            target_id=target_id,
            detail_json=detail_json,
            prev_hash=prev_hash,
            entry_hash=entry_hash,
        )
        db.add(entry)
        db.commit()
        db.refresh(entry)
        return entry


def verify_audit_chain(db: Session) -> dict[str, Any]:
    """Verify integrity of the entire append-only audit log chain.

    Supports both canonical v2 JSON hashes and legacy v1 pipe-delimited rows
    so pre-existing production Neon records continue to validate cleanly.
    """
    rows = db.query(AuditLog).order_by(AuditLog.id.asc()).all()
    prev_hash = GENESIS_HASH
    for row in rows:
        expected_v2 = _compute_entry_hash_v2(
            prev_hash=prev_hash,
            owner_id=row.owner_id,
            action=row.action,
            target_type=row.target_type,
            target_id=row.target_id,
            detail_json=row.detail_json,
        )
        expected_v1 = _compute_entry_hash_v1_legacy(
            prev_hash=prev_hash,
            owner_id=row.owner_id,
            action=row.action,
            target_type=row.target_type,
            target_id=row.target_id,
            detail_json=row.detail_json,
        )
        if row.prev_hash != prev_hash or row.entry_hash not in (expected_v2, expected_v1):
            return {
                "valid": False,
                "broken_at_id": row.id,
                "checked": len(rows),
                "last_hash": prev_hash,
            }
        prev_hash = row.entry_hash

    return {
        "valid": True,
        "checked": len(rows),
        "last_id": rows[-1].id if rows else None,
        "last_hash": prev_hash,
    }


def create_audit_checkpoint(db: Session) -> dict[str, Any]:
    """Create an HMAC-SHA256 signed checkpoint for external/independent retention."""
    status = verify_audit_chain(db)
    if not status["valid"]:
        raise ValueError(f"Cannot checkpoint invalid audit chain (broken at id={status.get('broken_at_id')}).")

    body = {
        "checked": status["checked"],
        "last_id": status.get("last_id"),
        "last_hash": status["last_hash"],
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    signature = hmac.new(_checkpoint_secret(), _canonical_json(body).encode("utf-8"), hashlib.sha256).hexdigest()
    return {**body, "signature": signature}


def verify_audit_checkpoint(db: Session, checkpoint: dict[str, Any]) -> dict[str, Any]:
    """Verify the current DB chain against a previously signed checkpoint (detects truncation/rewrites)."""
    sig = str(checkpoint.get("signature") or "")
    body = {k: checkpoint.get(k) for k in ("checked", "last_id", "last_hash", "created_at")}
    expected_sig = hmac.new(_checkpoint_secret(), _canonical_json(body).encode("utf-8"), hashlib.sha256).hexdigest()
    if not sig or not hmac.compare_digest(sig, expected_sig):
        return {"valid": False, "reason": "checkpoint_signature_invalid"}

    chain = verify_audit_chain(db)
    if not chain["valid"]:
        return {"valid": False, "reason": "chain_invalid", "broken_at_id": chain.get("broken_at_id")}

    last_id = checkpoint.get("last_id")
    if last_id is None:
        return {"valid": True, "reason": "empty_checkpoint"}

    anchor = db.get(AuditLog, int(last_id))
    if not anchor:
        return {"valid": False, "reason": "chain_truncated_or_deleted"}
    if anchor.entry_hash != checkpoint.get("last_hash"):
        return {"valid": False, "reason": "history_rewritten"}
    return {"valid": True, "reason": "checkpoint_verified", "anchored_id": int(last_id)}
