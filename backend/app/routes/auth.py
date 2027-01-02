import re

from fastapi import APIRouter, Depends, HTTPException, Response, status
from google.auth.transport import requests as google_requests
from google.oauth2 import id_token as google_id_token
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.config import settings
from app.core.audit import record_audit, verify_audit_chain
from app.core.security import (
    create_access_token,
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
    mode: str = "login"  # "login" | "signup"
    display_name: str | None = None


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
    if email in settings.admin_emails:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="This email is reserved for the EMMA Admin Portal.",
        )
    if len(payload.password) < 8:
        raise HTTPException(status_code=400, detail="Password must be at least 8 characters.")
    if db.query(User).filter(User.email == email).first():
        raise HTTPException(status_code=409, detail="Email is already registered.")

    user = User(
        email=email,
        name=payload.name.strip() or email.split("@")[0],
        password_hash=hash_password(payload.password),
        role="USER",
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

    token = create_access_token(user, scope="user")
    _set_session_cookie(response, token)
    record_audit(db, action="user.signup", target_type="user", target_id=user.id, owner_id=user.id)
    return _user_dict(user)


@router.post("/login")
def login(payload: LoginRequest, response: Response, db: Session = Depends(get_db)) -> dict:
    email = payload.email.strip().lower()
    if email in settings.admin_emails:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Administrator accounts must sign in through the EMMA Admin Portal.",
        )
    user = db.query(User).filter(User.email == email).first()
    if not user or not verify_password(payload.password, user.password_hash):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid email or password.")
    if user.role.upper() == "ADMIN":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Administrator accounts must sign in through the EMMA Admin Portal.",
        )

    token = create_access_token(user, scope="user")
    _set_session_cookie(response, token)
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
        claims = google_id_token.verify_firebase_token(
            token_str,
            google_requests.Request(),
            audience=settings.firebase_project_id,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired Firebase token.",
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Could not verify Firebase token.",
        ) from exc

    if not claims:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or expired Firebase token.")

    email = str(claims.get("email") or "").strip().lower()
    if not email:
        raise HTTPException(status_code=400, detail="Firebase token does not contain an email address.")
    if email in settings.admin_emails:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Administrator accounts must sign in through the EMMA Admin Portal.",
        )

    user = db.query(User).filter(User.email == email).first()
    if user and user.role.upper() == "ADMIN":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Administrator accounts must sign in through the EMMA Admin Portal.",
        )

    auth_mode = (payload.mode or "login").strip().lower()
    google_name = str(claims.get("name") or payload.display_name or "").strip()[:120]

    if not user:
        if auth_mode != "signup":
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="No account found for this Google email. Please click 'Sign up with Google' first.",
            )
        display_name = google_name or email.split("@")[0]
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
        if google_name and user.name == email.split("@")[0]:
            user.name = google_name
            db.commit()
            db.refresh(user)
        record_audit(db, action="user.firebase_login", target_type="user", target_id=user.id, owner_id=user.id)

    _set_session_cookie(response, create_access_token(user, scope="user"))
    return _user_dict(user)


@router.post("/logout")
def logout(response: Response) -> dict:
    response.delete_cookie(
        key=settings.cookie_name,
        path="/",
        httponly=True,
        secure=settings.cookie_secure,
        samesite="none" if settings.cookie_secure else "lax",
    )
    return {"ok": True}


@router.get("/me")
def me(current_user: User = Depends(get_current_user)) -> dict:
    return _user_dict(current_user)


@router.get("/audit/verify")
def verify_audit(current_user: User = Depends(get_current_user), db: Session = Depends(get_db)) -> dict:
    """Verify integrity of the append-only SHA-256 hash-chained audit log (non-sensitive summary for users)."""
    status_data = verify_audit_chain(db)
    return {"valid": bool(status_data.get("valid")), "checked": int(status_data.get("checked", 0))}
