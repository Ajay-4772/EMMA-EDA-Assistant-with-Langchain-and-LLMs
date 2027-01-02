"""Isolated Admin Panel API — strictly gated behind require_admin (RBAC: ADMIN only)."""

import hmac

from fastapi import APIRouter, Depends, HTTPException, Response, status
from pydantic import BaseModel
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.config import settings
from app.core.audit import record_audit, verify_audit_chain
from app.core.cache import query_cache
from app.core.security import (
    create_access_token,
    create_admin_unlock_token,
    get_current_admin_user,
    hash_password,
    require_admin,
    verify_password,
)
from app.core.telemetry import telemetry
from app.db.connection import get_db
from app.db.models import AuditLog, Chat, Dataset, Message, StreamSource, User, Workspace
from app.engines.storage_router import list_storage_providers
from app.llm.router import provider_status

router = APIRouter(prefix="/admin", tags=["admin"])


class UpdateRoleRequest(BaseModel):
    role: str  # USER | ADMIN


class AdminLoginRequest(BaseModel):
    email: str
    password: str


class AdminUnlockRequest(BaseModel):
    password: str


def _set_admin_cookies(response: Response, user: User, *, unlocked: bool) -> None:
    admin_ttl = settings.admin_jwt_ttl_seconds
    admin_token = create_access_token(user, scope="admin")
    response.set_cookie(
        key=settings.admin_cookie_name,
        value=admin_token,
        httponly=True,
        secure=settings.cookie_secure,
        samesite="none" if settings.cookie_secure else "lax",
        max_age=admin_ttl,
        path="/",
    )
    if unlocked:
        unlock_token = create_admin_unlock_token(user, ttl_seconds=admin_ttl)
        response.set_cookie(
            key="emma_admin_unlock",
            value=unlock_token,
            httponly=True,
            secure=settings.cookie_secure,
            samesite="none" if settings.cookie_secure else "lax",
            max_age=admin_ttl,
            path="/",
        )


@router.post("/login")
def admin_login(payload: AdminLoginRequest, response: Response, db: Session = Depends(get_db)) -> dict:
    """Dedicated Admin Portal login — issues isolated emma_admin_session cookie only."""
    email = payload.email.strip().lower()
    user = db.query(User).filter(User.email == email).first()

    # Safe bootstrap: auto-provision admin in DB if listed in ADMIN_EMAILS and matches ADMIN_PANEL_PASSWORD
    if (
        not user
        and email in settings.admin_emails
        and settings.admin_panel_password
        and hmac.compare_digest(payload.password, settings.admin_panel_password)
    ):
        user = User(
            email=email,
            name="Admin",
            password_hash=hash_password(payload.password),
            role="ADMIN",
        )
        db.add(user)
        db.flush()
        db.add(Workspace(owner_id=user.id, name="Admin Workspace"))
        db.commit()
        db.refresh(user)
        record_audit(db, action="admin.bootstrap", target_type="user", target_id=user.id, owner_id=user.id)

    if not user or not verify_password(payload.password, user.password_hash):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid email or password.")

    if email in settings.admin_emails and user.role != "ADMIN":
        user.role = "ADMIN"
        db.commit()
        db.refresh(user)

    if user.role.upper() != "ADMIN":
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Admin privileges required.")

    unlocked = not settings.admin_panel_password or hmac.compare_digest(
        payload.password, settings.admin_panel_password
    )
    _set_admin_cookies(response, user, unlocked=unlocked)
    record_audit(db, action="admin.login", target_type="admin", target_id=user.id, owner_id=user.id)
    return {"id": user.id, "email": user.email, "name": user.name, "role": user.role}


@router.post("/logout")
def admin_logout(response: Response) -> dict:
    samesite = "none" if settings.cookie_secure else "lax"
    response.delete_cookie(
        key=settings.admin_cookie_name,
        path="/",
        httponly=True,
        secure=settings.cookie_secure,
        samesite=samesite,
    )
    response.delete_cookie(
        key="emma_admin_unlock",
        path="/",
        httponly=True,
        secure=settings.cookie_secure,
        samesite=samesite,
    )
    return {"ok": True}


@router.post("/unlock")
def admin_unlock(
    payload: AdminUnlockRequest,
    response: Response,
    current_user: User = Depends(get_current_admin_user),
    db: Session = Depends(get_db),
) -> dict:
    """Verify the dedicated ADMIN_PANEL_PASSWORD and issue a 1-hour unlock cookie."""
    if current_user.role.upper() != "ADMIN":
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Admin privileges required.")
    if not settings.admin_panel_password:
        return {"ok": True, "password_required": False}
    if not hmac.compare_digest(payload.password, settings.admin_panel_password):
        record_audit(db, action="admin.unlock.failed", target_type="admin", target_id=current_user.id, owner_id=current_user.id)
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid admin password.")

    admin_ttl = settings.admin_jwt_ttl_seconds
    token = create_admin_unlock_token(current_user, ttl_seconds=admin_ttl)
    response.set_cookie(
        key="emma_admin_unlock",
        value=token,
        httponly=True,
        secure=settings.cookie_secure,
        samesite="none" if settings.cookie_secure else "lax",
        max_age=admin_ttl,
        path="/",
    )
    record_audit(db, action="admin.unlock.ok", target_type="admin", target_id=current_user.id, owner_id=current_user.id)
    return {"ok": True, "password_required": True}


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
