import hashlib
import json
from typing import Any

from sqlalchemy.orm import Session

from app.db.models import AuditLog

GENESIS_HASH = "0" * 64


def record_audit(
    db: Session,
    *,
    action: str,
    target_type: str,
    target_id: str = "",
    owner_id: str | None = None,
    detail: dict[str, Any] | None = None,
) -> AuditLog:
    """Append a tamper-evident hash-chained entry to audit_logs."""
    last = db.query(AuditLog).order_by(AuditLog.id.desc()).first()
    prev_hash = last.entry_hash if last else GENESIS_HASH
    detail_json = json.dumps(detail or {}, sort_keys=True, default=str)

    payload = f"{prev_hash}|{owner_id or ''}|{action}|{target_type}|{target_id}|{detail_json}"
    entry_hash = hashlib.sha256(payload.encode("utf-8")).hexdigest()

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
    """Verify integrity of the entire append-only audit log chain."""
    rows = db.query(AuditLog).order_by(AuditLog.id.asc()).all()
    prev_hash = GENESIS_HASH
    for row in rows:
        payload = f"{prev_hash}|{row.owner_id or ''}|{row.action}|{row.target_type}|{row.target_id}|{row.detail_json}"
        expected = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        if row.prev_hash != prev_hash or row.entry_hash != expected:
            return {"valid": False, "broken_at_id": row.id, "checked": len(rows)}
        prev_hash = row.entry_hash
    return {"valid": True, "checked": len(rows)}
