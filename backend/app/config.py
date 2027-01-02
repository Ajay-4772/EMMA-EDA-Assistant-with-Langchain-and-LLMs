import io
import os
import secrets
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parents[1]
ROOT_DIR = BACKEND_DIR.parent


def _load_env_multi_encoding(path: Path) -> None:
    if not path.exists():
        return
    raw = path.read_bytes()
    for encoding in ("utf-8-sig", "utf-16", "utf-16-le", "utf-16-be", "cp1252"):
        try:
            text = raw.decode(encoding)
            load_dotenv(stream=io.StringIO(text), override=False)
            return
        except UnicodeDecodeError:
            continue


# Load backend/.env first, then root .env (without overriding real OS env vars)
_load_env_multi_encoding(BACKEND_DIR / ".env")
_load_env_multi_encoding(ROOT_DIR / ".env")


def _bool_env(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _has_real_key(name: str) -> bool:
    value = os.getenv(name, "").strip()
    if not value:
        return False
    lowered = value.lower()
    placeholders = ("your_", "replace", "changeme", "example", "dummy", "sk-...")
    return not any(token in lowered for token in placeholders)


@dataclass(frozen=True)
class Settings:
    app_name: str
    data_dir: Path
    uploads_dir: Path
    database_url: str
    allowed_origins: list[str]
    max_upload_bytes: int
    query_timeout_seconds: int
    max_result_rows: int
    duckdb_memory_limit: str
    duckdb_threads: int
    duckdb_max_concurrency: int
    duckdb_temp_dir: Path
    jwt_secret: str
    jwt_secret_ephemeral: bool
    jwt_ttl_seconds: int
    admin_jwt_ttl_seconds: int
    cookie_secure: bool
    cookie_name: str
    admin_cookie_name: str
    llm_provider_order: list[str]
    gemini_api_key: str | None
    gemini_model: str
    groq_api_key: str | None
    groq_model: str
    ollama_enabled: bool
    ollama_url: str
    ollama_model: str
    firebase_project_id: str | None
    admin_emails: set[str]
    admin_panel_password: str | None


def load_settings() -> Settings:
    raw_data_dir = os.getenv("DATA_DIR", str(BACKEND_DIR / "data"))
    data_dir = Path(raw_data_dir)
    if not data_dir.is_absolute():
        data_dir = (BACKEND_DIR / data_dir).resolve()
    uploads_dir = data_dir / "uploads"
    data_dir.mkdir(parents=True, exist_ok=True)
    uploads_dir.mkdir(parents=True, exist_ok=True)

    default_db = f"sqlite:///{(data_dir / 'emma.db').as_posix()}"
    database_url = os.getenv("DATABASE_URL", default_db).strip() or default_db
    # Normalize Neon/Postgres URLs so SQLAlchemy uses psycopg2-binary automatically
    if database_url.startswith("postgres://"):
        database_url = "postgresql+psycopg2://" + database_url[len("postgres://") :]
    elif database_url.startswith("postgresql://"):
        database_url = "postgresql+psycopg2://" + database_url[len("postgresql://") :]

    raw_origins = os.getenv("ALLOWED_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000")
    allowed_origins = [o.strip() for o in raw_origins.split(",") if o.strip()]

    raw_secret = os.getenv("JWT_SECRET", "").strip()
    is_placeholder = any(tok in raw_secret.lower() for tok in ("change-this", "replace", "your_"))
    if raw_secret and not is_placeholder:
        jwt_secret = raw_secret
        jwt_secret_ephemeral = False
    else:
        # Fail-safe: never use a hardcoded predictable secret.
        # Generate a cryptographically strong ephemeral secret for local dev.
        jwt_secret = secrets.token_urlsafe(48)
        jwt_secret_ephemeral = True

    order_raw = os.getenv("LLM_PROVIDER_ORDER", "gemini,groq,ollama")
    provider_order = [p.strip().lower() for p in order_raw.split(",") if p.strip()]

    duckdb_temp_dir = data_dir / "duckdb_tmp"
    duckdb_temp_dir.mkdir(parents=True, exist_ok=True)

    return Settings(
        app_name="EMMA Analytics Workbench",
        data_dir=data_dir,
        uploads_dir=uploads_dir,
        database_url=database_url,
        allowed_origins=allowed_origins,
        max_upload_bytes=int(os.getenv("MAX_UPLOAD_MB", "100")) * 1024 * 1024,
        query_timeout_seconds=max(1, int(os.getenv("QUERY_TIMEOUT_SECONDS", "10"))),
        max_result_rows=max(1, int(os.getenv("MAX_RESULT_ROWS", "200"))),
        duckdb_memory_limit=os.getenv("DUCKDB_MEMORY_LIMIT", "512MB").strip() or "512MB",
        duckdb_threads=max(1, min(int(os.getenv("DUCKDB_THREADS", "2")), 8)),
        duckdb_max_concurrency=max(1, min(int(os.getenv("DUCKDB_MAX_CONCURRENCY", "4")), 32)),
        duckdb_temp_dir=duckdb_temp_dir,
        jwt_secret=jwt_secret,
        jwt_secret_ephemeral=jwt_secret_ephemeral,
        jwt_ttl_seconds=max(300, int(os.getenv("JWT_TTL_SECONDS", "14400"))),
        admin_jwt_ttl_seconds=max(300, int(os.getenv("ADMIN_JWT_TTL_SECONDS", "1800"))),
        cookie_secure=_bool_env("COOKIE_SECURE", False),
        cookie_name="emma_session",
        admin_cookie_name="emma_admin_session",
        llm_provider_order=provider_order,
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip() if _has_real_key("GEMINI_API_KEY") else None,
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip(),
        groq_api_key=os.getenv("GROQ_API_KEY", "").strip() if _has_real_key("GROQ_API_KEY") else None,
        groq_model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile").strip(),
        ollama_enabled=_bool_env("OLLAMA_ENABLED", True),
        ollama_url=os.getenv("OLLAMA_URL", "http://localhost:11434").strip().rstrip("/"),
        ollama_model=os.getenv("OLLAMA_MODEL", "llama3.2").strip(),
        firebase_project_id=os.getenv("FIREBASE_PROJECT_ID", "").strip() or None,
        admin_emails={
            e.strip().strip('"').strip("'").lower()
            for e in (os.getenv("ADMIN_EMAILS") or os.getenv("ADMIN_EMAIL") or "").split(",")
            if e.strip()
        },
        admin_panel_password=(os.getenv("ADMIN_PANEL_PASSWORD", "").strip().strip('"').strip("'")) or None,
    )


settings = load_settings()
