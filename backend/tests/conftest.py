"""Isolate pytest completely from production Neon PostgreSQL using a local test SQLite DB."""

import os
import tempfile
from pathlib import Path

_test_dir = Path(tempfile.mkdtemp(prefix="emma_pytest_"))
os.environ["DATABASE_URL"] = f"sqlite:///{(_test_dir / 'test_emma.db').as_posix()}"
os.environ["DATA_DIR"] = str(_test_dir)

from app.db.connection import init_db  # noqa: E402

init_db()
