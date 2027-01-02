"""Phase 3 tests: Audit log integrity, redaction, concurrency, truncation, and checkpoints."""

import concurrent.futures
import json

from app.core.audit import (
    create_audit_checkpoint,
    record_audit,
    verify_audit_chain,
    verify_audit_checkpoint,
)
from app.db.connection import SessionLocal, init_db
from app.db.models import AuditLog


def _reset_audit():
    init_db()
    db = SessionLocal()
    try:
        db.query(AuditLog).delete()
        db.commit()
    finally:
        db.close()


def test_audit_detects_modification_deletion_and_reordering():
    _reset_audit()
    db = SessionLocal()
    try:
        e1 = record_audit(db, action="a1", target_type="t", target_id="1", owner_id="u1")
        e2 = record_audit(db, action="a2", target_type="t", target_id="2", owner_id="u1")
        e3 = record_audit(db, action="a3", target_type="t", target_id="3", owner_id="u1")
        assert verify_audit_chain(db)["valid"] is True

        # Modification
        e2.action = "tampered"
        db.commit()
        assert verify_audit_chain(db)["valid"] is False
        e2.action = "a2"
        db.commit()
        assert verify_audit_chain(db)["valid"] is True

        # Reordering (swap actions between e1 and e3)
        e1.action, e3.action = e3.action, e1.action
        db.commit()
        assert verify_audit_chain(db)["valid"] is False
        e1.action, e3.action = e3.action, e1.action
        db.commit()
        assert verify_audit_chain(db)["valid"] is True

        # Deletion (middle row)
        db.delete(e2)
        db.commit()
        assert verify_audit_chain(db)["valid"] is False
    finally:
        db.close()


def test_audit_checkpoint_detects_truncation_and_tampered_signature():
    _reset_audit()
    db = SessionLocal()
    try:
        record_audit(db, action="ev1", target_type="t", target_id="1", owner_id="u1")
        e2 = record_audit(db, action="ev2", target_type="t", target_id="2", owner_id="u1")
        cp = create_audit_checkpoint(db)
        assert verify_audit_checkpoint(db, cp)["valid"] is True

        # Appending new records keeps checkpoint valid
        record_audit(db, action="ev3", target_type="t", target_id="3", owner_id="u1")
        assert verify_audit_checkpoint(db, cp)["valid"] is True

        # Tampered checkpoint signature fails
        bad_cp = {**cp, "signature": "0" * 64}
        assert verify_audit_checkpoint(db, bad_cp)["reason"] == "checkpoint_signature_invalid"

        # Truncating tail record e2 breaks checkpoint anchor
        db.delete(e2)
        db.commit()
        res = verify_audit_checkpoint(db, cp)
        assert res["valid"] is False
    finally:
        db.close()


def test_audit_redacts_sensitive_fields():
    _reset_audit()
    db = SessionLocal()
    try:
        entry = record_audit(
            db,
            action="secret.test",
            target_type="user",
            target_id="u1",
            detail={"password": "my-password", "api_key": "sk-123", "safe": "ok", "nested": {"token": "abc"}},
        )
        parsed = json.loads(entry.detail_json)
        assert parsed["password"] == "[REDACTED]"
        assert parsed["api_key"] == "[REDACTED]"
        assert parsed["nested"]["token"] == "[REDACTED]"
        assert parsed["safe"] == "ok"
    finally:
        db.close()


def test_concurrent_audit_writes_preserve_valid_chain():
    _reset_audit()

    def _write(i: int) -> None:
        session = SessionLocal()
        try:
            record_audit(session, action=f"concurrent.{i}", target_type="t", target_id=str(i), owner_id="u1")
        finally:
            session.close()

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(_write, range(12)))

    db = SessionLocal()
    try:
        status = verify_audit_chain(db)
        assert status["valid"] is True
        assert status["checked"] == 12
    finally:
        db.close()
