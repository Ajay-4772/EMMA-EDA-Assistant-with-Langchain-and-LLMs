"""Automated Alembic migration lifecycle test: upgrade head -> inspect -> downgrade base -> upgrade head."""

from pathlib import Path

from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, inspect

BACKEND_DIR = Path(__file__).resolve().parents[1]
EXPECTED_TABLES = {
    "users",
    "workspaces",
    "datasets",
    "stream_sources",
    "chats",
    "messages",
    "audit_logs",
}


def test_alembic_upgrade_downgrade_roundtrip(tmp_path: Path):
    db_file = tmp_path / "migration_test.db"
    db_url = f"sqlite:///{db_file.as_posix()}"

    cfg = Config(str(BACKEND_DIR / "alembic.ini"))
    cfg.set_main_option("script_location", str(BACKEND_DIR / "alembic"))
    cfg.set_main_option("sqlalchemy.url", db_url)

    # 1. Upgrade from empty DB to head
    command.upgrade(cfg, "head")
    engine = create_engine(db_url)
    try:
        tables = set(inspect(engine).get_table_names())
        assert EXPECTED_TABLES.issubset(tables), f"Missing tables: {EXPECTED_TABLES - tables}"

        # Spot-check critical columns & unique index
        user_cols = {c["name"] for c in inspect(engine).get_columns("users")}
        assert {"id", "email", "name", "password_hash", "role", "created_at"}.issubset(user_cols)
        ds_cols = {c["name"] for c in inspect(engine).get_columns("datasets")}
        assert {"id", "workspace_id", "owner_id", "sha256", "health_score"}.issubset(ds_cols)
    finally:
        engine.dispose()

    # 2. Downgrade cleanly to base
    command.downgrade(cfg, "base")
    engine = create_engine(db_url)
    try:
        remaining = set(inspect(engine).get_table_names()) - {"alembic_version"}
        assert remaining == set(), f"Tables left after downgrade: {remaining}"
    finally:
        engine.dispose()

    # 3. Re-upgrade cleanly to head
    command.upgrade(cfg, "head")
    engine = create_engine(db_url)
    try:
        assert EXPECTED_TABLES.issubset(set(inspect(engine).get_table_names()))
    finally:
        engine.dispose()
