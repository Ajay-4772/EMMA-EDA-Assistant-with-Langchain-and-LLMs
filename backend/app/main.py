import logging
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.config import settings
from app.core.cache import query_cache
from app.core.security import require_admin
from app.core.telemetry import auth_rate_limiter, telemetry
from app.db.connection import get_db, init_db
from app.routes import admin, auth, chat, dashboards, datasets, streams, workspaces

logger = logging.getLogger("emma.api")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    yield


app = FastAPI(
    title=settings.app_name,
    description="Free, open-source AI Data Analytics Workbench powered by DuckDB, streaming windows, and verifiable Proof Cards.",
    version="3.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization", "X-Stream-Token", "X-Request-ID"],
    expose_headers=["X-Process-Time-Ms", "X-Request-ID"],
)


def _client_ip(request: Request) -> str:
    forwarded = request.headers.get("X-Forwarded-For", "").strip()
    if forwarded:
        first = forwarded.split(",", 1)[0].strip()
        if first:
            return first
    return request.client.host if request.client else "unknown"


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    request_id = getattr(request.state, "request_id", None) or request.headers.get("X-Request-ID") or str(uuid.uuid4())
    logger.exception("Unhandled exception [request_id=%s] on %s %s: %s", request_id, request.method, request.url.path, type(exc).__name__)
    telemetry.record(500, 0.0)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error.", "request_id": request_id},
        headers={"X-Request-ID": request_id},
    )


@app.middleware("http")
async def security_and_telemetry_middleware(request: Request, call_next):
    request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
    request.state.request_id = request_id
    # Rate-limit auth login/signup/admin-unlock attempts per client IP
    if request.method == "POST" and request.url.path in {
        "/api/auth/login",
        "/api/auth/signup",
        "/api/auth/firebase",
        "/api/admin/login",
        "/api/admin/unlock",
    }:
        client_ip = _client_ip(request)
        if not auth_rate_limiter.allow(client_ip):
            telemetry.record(429, 0.0)
            return JSONResponse(
                status_code=429,
                content={"detail": "Too many authentication attempts. Please wait a minute and try again."},
                headers={"X-Request-ID": request_id},
            )

    start = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    telemetry.record(response.status_code, elapsed_ms)

    response.headers["X-Request-ID"] = request_id
    response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.2f}"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Permissions-Policy"] = "geolocation=(), microphone=(), camera=()"
    if settings.cookie_secure:
        response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
    return response


app.include_router(auth.router, prefix="/api")
app.include_router(admin.router, prefix="/api")
app.include_router(workspaces.router, prefix="/api")
app.include_router(datasets.router, prefix="/api")
app.include_router(streams.router, prefix="/api")
app.include_router(dashboards.router, prefix="/api")
app.include_router(chat.router, prefix="/api")


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "service": "emma-v3",
        "version": "3.1.0",
        "engine": "duckdb",
        "jwt_secret_mode": "ephemeral_dev" if settings.jwt_secret_ephemeral else "configured",
    }


@app.get("/ready")
def ready(db: Session = Depends(get_db)):
    try:
        db.execute(text("SELECT 1"))
        return {"status": "ready", "database": "connected"}
    except Exception as exc:
        logger.warning("Readiness check failed: %s", type(exc).__name__)
        return JSONResponse(
            status_code=503,
            content={"status": "not_ready", "database": "unreachable"},
        )


@app.get("/api/metrics")
def metrics(_admin=Depends(require_admin)) -> dict:
    data = telemetry.snapshot()
    data["query_cache"] = query_cache.stats()
    data["firebase_auth_configured"] = bool(settings.firebase_project_id)
    return data
