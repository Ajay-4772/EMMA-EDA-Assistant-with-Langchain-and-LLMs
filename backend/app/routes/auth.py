import hmac
import re

import httpx
from fastapi import APIRouter, Depends, HTTPException, Response, status
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.config import settings
from app.core.audit import record_audit, verify_audit_chain
from app.core.security import (
    create_access_token,
    create_admin_unlock_token,
    get_current_user,
    hash_password,
    verify_password,
)
from app.db.connection import get_db
from app.db.models import User, Workspace

router = APIRouter(prefix="/auth", tags=["auth"])

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


class SignupRequest(BaseModel):
    name: str
    email: str
    password: str


class LoginRequest(BaseModel):
    email: str
    password: str


class FirebaseTokenRequest(BaseModel):
    id_token: str


def _set_session_cookie(response: Response, token: str) -> None:
    response.set_cookie(
        key=settings.cookie_name,
        value=token,
        httponly=True,
        secure=settings.cookie_secure,
        samesite="none" if settings.cookie_secure else "lax",
        max_age=settings.jwt_ttl_seconds,
        path="/",
    )


def _user_dict(user: User) -> dict:
    return {"id": user.id, "email": user.email, "name": user.name, "role": user.role}


@router.post("/signup", status_code=status.HTTP_201_CREATED)
def signup(payload: SignupRequest, response: Response, db: Session = Depends(get_db)) -> dict:
    email = payload.email.strip().lower()
    if not EMAIL_RE.match(email):
        raise HTTPException(status_code=400, detail="Please enter a valid email address.")
    if len(payload.password) < 8:
        raise HTTPException(status_code=400, detail="Password must be at least 8 characters.")
    if db.query(User).filter(User.email == email).first():
        raise HTTPException(status_code=409, detail="Email is already registered.")

    role = "ADMIN" if email in settings.admin_emails else "USER"
    user = User(
        email=email,
        name=payload.name.strip() or email.split("@")[0],
        password_hash=hash_password(payload.password),
        role=role,
    )
    db.add(user)
    db.flush()

    # Provision a default company workspace so the user can start immediately
    default_ws = Workspace(
        owner_id=user.id,
        name=f"{user.name}'s Analytics Workspace",
        industry="",
        company_summary="",
        goals="",
    )
    db.add(default_ws)
    db.commit()
    db.refresh(user)

    token = create_access_token(user)
    _set_session_cookie(response, token)
    record_audit(db, action="user.signup", target_type="user", target_id=user.id, owner_id=user.id)
    return _user_dict(user)


@router.post("/login")
def login(payload: LoginRequest, response: Response, db: Session = Depends(get_db)) -> dict:
    email = payload.email.strip().lower()
    user = db.query(User).filter(User.email == email).first()

    # Safe bootstrap: if email is listed in ADMIN_EMAILS and matches ADMIN_PANEL_PASSWORD,
    # auto-provision the admin account in Neon/Postgres on first login (no hardcoded password).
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

    token = create_access_token(user)
    _set_session_cookie(response, token)
    # If logging in as ADMIN and password matches ADMIN_PANEL_PASSWORD (or no separate
    # admin password is set), issue the unlock cookie immediately so the user isn't prompted twice.
    if user.role.upper() == "ADMIN" and (
        not settings.admin_panel_password
        or hmac.compare_digest(payload.password, settings.admin_panel_password)
    ):
        unlock_token = create_admin_unlock_token(user, ttl_seconds=3600)
        response.set_cookie(
            key="emma_admin_unlock",
            value=unlock_token,
            httponly=True,
            secure=settings.cookie_secure,
            samesite="none" if settings.cookie_secure else "lax",
            max_age=3600,
            path="/",
        )
    record_audit(db, action="user.login", target_type="user", target_id=user.id, owner_id=user.id)
    return _user_dict(user)


@router.post("/firebase")
def firebase_auth(payload: FirebaseTokenRequest, response: Response, db: Session = Depends(get_db)) -> dict:
    """Verify a Firebase Auth ID token and issue an EMMA HttpOnly session cookie.

    Fail-safe: returns 503 if FIREBASE_PROJECT_ID is not configured.
    """
    if not settings.firebase_project_id:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Firebase Auth is not configured yet. Set FIREBASE_PROJECT_ID in your .env file.",
        )
    token_str = payload.id_token.strip()
    if not token_str:
        raise HTTPException(status_code=400, detail="Missing Firebase ID token.")

    try:
        verify_resp = httpx.get(
            "https://oauth2.googleapis.com/tokeninfo",
            params={"id_token": token_str},
            timeout=8.0,
        )
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail="Could not reach Firebase verification endpoint.") from exc

    if verify_resp.status_code != 200:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or expired Firebase token.")

    claims = verify_resp.json()
    expected_iss = f"https://securetoken.google.com/{settings.firebase_project_id}"
    if claims.get("aud") != settings.firebase_project_id and claims.get("iss") != expected_iss:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Firebase token audience mismatch.")

    email = str(claims.get("email") or "").strip().lower()
    if not email:
        raise HTTPException(status_code=400, detail="Firebase token does not contain an email address.")

    user = db.query(User).filter(User.email == email).first()
    if not user:
        display_name = str(claims.get("name") or email.split("@")[0]).strip()[:120]
        user = User(
            email=email,
            name=display_name,
            password_hash="firebase_managed",
            role="USER",
        )
        db.add(user)
        db.flush()
        db.add(Workspace(owner_id=user.id, name=f"{user.name}'s Analytics Workspace"))
        db.commit()
        db.refresh(user)
        record_audit(db, action="user.firebase_signup", target_type="user", target_id=user.id, owner_id=user.id)
    else:
        record_audit(db, action="user.firebase_login", target_type="user", target_id=user.id, owner_id=user.id)

    _set_session_cookie(response, create_access_token(user))
    return _user_dict(user)


@router.post("/logout")
def logout(response: Response) -> dict:
    response.delete_cookie(key=settings.cookie_name, path="/")
    response.delete_cookie(key="emma_admin_unlock", path="/")
    return {"ok": True}


@router.get("/me")
def me(current_user: User = Depends(get_current_user)) -> dict:
    return _user_dict(current_user)


@router.get("/audit/verify")
def verify_audit(current_user: User = Depends(get_current_user), db: Session = Depends(get_db)) -> dict:
    """Verify integrity of the append-only SHA-256 hash-chained audit log."""
    return verify_audit_chain(db)
