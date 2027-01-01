"""Isolated Admin Panel API — strictly gated behind require_admin (RBAC: ADMIN only)."""

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.core.audit import record_audit, verify_audit_chain
from app.core.cache import query_cache
from app.core.security import require_admin
from app.core.telemetry import telemetry
from app.db.connection import get_db
from app.db.models import AuditLog, Chat, Dataset, Message, StreamSource, User, Workspace
from app.engines.storage_router import list_storage_providers
from app.llm.router import provider_status

router = APIRouter(prefix="/admin", tags=["admin"])


class UpdateRoleRequest(BaseModel):
    role: str  # USER | ADMIN


@router.get("/overview")
def admin_overview(
    admin_user: User = Depends(require_admin),
    db: Session = Depends(get_db),
) -> dict:
    """High-level application, telemetry, storage, and LLM overview."""
    counts = {
        "users": int(db.query(func.count(User.id)).scalar() or 0),
        "workspaces": int(db.query(func.count(Workspace.id)).scalar() or 0),
        "datasets": int(db.query(func.count(Dataset.id)).scalar() or 0),
        "chats": int(db.query(func.count(Chat.id)).scalar() or 0),
        "messages": int(db.query(func.count(Message.id)).scalar() or 0),
        "streams": int(db.query(func.count(StreamSource.id)).scalar() or 0),
        "audit_logs": int(db.query(func.count(AuditLog.id)).scalar() or 0),
    }
    return {
        "counts": counts,
        "telemetry": telemetry.snapshot(),
        "query_cache": query_cache.stats(),
        "llm_providers": provider_status(),
        "storage": list_storage_providers(),
        "audit_chain": verify_audit_chain(db),
        "viewer": {"id": admin_user.id, "email": admin_user.email, "name": admin_user.name},
    }


@router.get("/users")
def admin_list_users(
    _admin_user: User = Depends(require_admin),
    db: Session = Depends(get_db),
) -> dict:
    users = db.query(User).order_by(User.created_at.desc()).all()
    items = []
    for u in users:
        ws_count = int(db.query(func.count(Workspace.id)).filter(Workspace.owner_id == u.id).scalar() or 0)
        ds_count = int(db.query(func.count(Dataset.id)).filter(Dataset.owner_id == u.id).scalar() or 0)
        chat_count = int(db.query(func.count(Chat.id)).filter(Chat.owner_id == u.id).scalar() or 0)
        items.append({
            "id": u.id,
            "email": u.email,
            "name": u.name,
            "role": u.role,
            "created_at": u.created_at.isoformat(),
            "workspaces": ws_count,
            "datasets": ds_count,
            "chats": chat_count,
        })
    return {"users": items}


@router.patch("/users/{user_id}/role")
def admin_update_user_role(
    user_id: str,
    payload: UpdateRoleRequest,
    admin_user: User = Depends(require_admin),
    db: Session = Depends(get_db),
) -> dict:
    new_role = payload.role.strip().upper()
    if new_role not in {"USER", "ADMIN"}:
        raise HTTPException(status_code=400, detail="Role must be USER or ADMIN.")
    if user_id == admin_user.id and new_role != "ADMIN":
        raise HTTPException(status_code=400, detail="You cannot demote your own admin account.")

    target = db.get(User, user_id)
    if not target:
        raise HTTPException(status_code=404, detail="User not found.")

    old_role = target.role
    target.role = new_role
    db.commit()
    record_audit(
        db,
        action="admin.user.role_change",
        target_type="user",
        target_id=target.id,
        owner_id=admin_user.id,
        detail={"old_role": old_role, "new_role": new_role, "target_email": target.email},
    )
    return {"id": target.id, "email": target.email, "role": target.role}


@router.delete("/users/{user_id}")
def admin_delete_user(
    user_id: str,
    admin_user: User = Depends(require_admin),
    db: Session = Depends(get_db),
) -> dict:
    if user_id == admin_user.id:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="You cannot delete your own account.")

    target = db.get(User, user_id)
    if not target:
        raise HTTPException(status_code=404, detail="User not found.")

    email = target.email
    db.delete(target)
    db.commit()
    record_audit(
        db,
        action="admin.user.delete",
        target_type="user",
        target_id=user_id,
        owner_id=admin_user.id,
        detail={"target_email": email},
    )
    return {"ok": True}


@router.get("/audit-logs")
def admin_audit_logs(
    limit: int = 50,
    _admin_user: User = Depends(require_admin),
    db: Session = Depends(get_db),
) -> dict:
    cap = max(1, min(int(limit), 200))
    rows = db.query(AuditLog).order_by(AuditLog.id.desc()).limit(cap).all()
    return {
        "logs": [
            {
                "id": r.id,
                "action": r.action,
                "target_type": r.target_type,
                "target_id": r.target_id,
                "owner_id": r.owner_id,
                "detail_json": r.detail_json,
                "entry_hash": r.entry_hash[:12],
                "created_at": r.created_at.isoformat(),
            }
            for r in rows
        ],
        "integrity": verify_audit_chain(db),
    }
