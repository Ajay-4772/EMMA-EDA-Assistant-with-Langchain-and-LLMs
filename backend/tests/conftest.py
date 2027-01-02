"""Isolate pytest completely from production Neon PostgreSQL using a local test SQLite DB."""

import os
import tempfile
from pathlib import Path

_test_dir = Path(tempfile.mkdtemp(prefix="emma_pytest_"))
os.environ["DATABASE_URL"] = f"sqlite:///{(_test_dir / 'test_emma.db').as_posix()}"
os.environ["DATA_DIR"] = str(_test_dir)

import pytest  # noqa: E402

from app.core.telemetry import auth_rate_limiter  # noqa: E402
from app.db.connection import init_db  # noqa: E402

init_db()


@pytest.fixture(autouse=True)
def _reset_auth_rate_limiter():
    with auth_rate_limiter._lock:
        auth_rate_limiter._hits.clear()
    yield
