"""Phase 1 tests: DuckDB engine hardening, resource limits, cancellation, and upload validation."""

from dataclasses import replace
from io import BytesIO
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import config
from app.engines import duckdb_engine
from app.engines.duckdb_engine import (
    EngineBusyError,
    QueryTimeoutError,
    _managed_duckdb_connection,
    execute_sandboxed_query,
)
from app.main import app
from app.services.data_store import sanitize_filename, validate_file_signature


def test_sanitize_filename_strips_traversal_and_separators():
    assert sanitize_filename("../../etc/passwd.csv") == "passwd.csv"
    assert sanitize_filename(r"..\..\secret\report.csv") == "report.csv"
    with pytest.raises(ValueError):
        sanitize_filename("..")
    with pytest.raises(ValueError):
        sanitize_filename("")


def test_validate_file_signature_blocks_spoofed_uploads():
    with pytest.raises(ValueError, match="Parquet"):
        validate_file_signature(".parquet", b"NOT_PARQUET", 16)
    with pytest.raises(ValueError, match="ZIP"):
        validate_file_signature(".xlsx", b"plain text", 10)
    with pytest.raises(ValueError, match="binary"):
        validate_file_signature(".csv", b"col1,col2\n\x00\x01\x02", 14)

    # Valid signatures pass
    validate_file_signature(".parquet", b"PAR1xxxx", 16)
    validate_file_signature(".xlsx", b"PK\x03\x04xxxx", 16)
    validate_file_signature(".csv", b"id,value\n1,10\n", 14)


def test_duckdb_query_timeout_cancels_slow_query(tmp_path: Path):
    csv_path = tmp_path / "small.csv"
    rows = ["id,val"] + [f"{i},{i * 3}" for i in range(600)]
    csv_path.write_text("\n".join(rows) + "\n", encoding="utf-8", newline="\n")

    # Authorized 4-way self-cross-join with expression forces scan > 1s and triggers conn.interrupt()
    slow_sql = (
        "SELECT SUM(a.val * b.val + c.val * d.val) AS c FROM data a "
        "CROSS JOIN data b CROSS JOIN data c CROSS JOIN data d"
    )
    with pytest.raises(QueryTimeoutError):
        execute_sandboxed_query(csv_path, slow_sql, timeout_seconds=1)


def test_duckdb_temp_dir_cleaned_up(tmp_path: Path):
    csv_path = tmp_path / "cleanup.csv"
    csv_path.write_text("k,v\na,1\nb,2\n", encoding="utf-8", newline="\n")
    before = set(config.settings.duckdb_temp_dir.iterdir())
    res = execute_sandboxed_query(csv_path, "SELECT SUM(v) AS total FROM data")
    after = set(config.settings.duckdb_temp_dir.iterdir())
    assert res.rows == [{"total": 3}]
    assert after == before


def test_duckdb_concurrency_limit_raises_busy(monkeypatch):
    patched = replace(config.settings, duckdb_max_concurrency=1)
    monkeypatch.setattr(config, "settings", patched)
    monkeypatch.setattr(duckdb_engine, "settings", patched)

    with _managed_duckdb_connection(timeout_seconds=5, acquire_timeout=0.5):
        with pytest.raises(EngineBusyError):
            with _managed_duckdb_connection(timeout_seconds=5, acquire_timeout=0.1):
                pass


def test_upload_api_rejects_malformed_and_spoofed_files():
    client = TestClient(app)
    client.post("/api/auth/signup", json={"name": "HardU", "email": "hardu@example.com", "password": "Password123!"})
    ws_id = client.get("/api/workspaces").json()["workspaces"][0]["id"]

    # Spoofed Parquet file
    r1 = client.post(
        "/api/datasets/upload",
        data={"workspace_id": ws_id},
        files={"file": ("fake.parquet", BytesIO(b"not a parquet file at all"), "application/octet-stream")},
    )
    assert r1.status_code == 400
    assert "parquet" in r1.json()["detail"].lower()

    # Binary content disguised as CSV
    r2 = client.post(
        "/api/datasets/upload",
        data={"workspace_id": ws_id},
        files={"file": ("bad.csv", BytesIO(b"a,b\n\x00\x00\x01\x02"), "text/csv")},
    )
    assert r2.status_code == 400
    assert "binary" in r2.json()["detail"].lower()

    # Valid CSV uploaded with traversal filename is sanitized safely
    r3 = client.post(
        "/api/datasets/upload",
        data={"workspace_id": ws_id},
        files={"file": ("../../clean.csv", BytesIO(b"region,sales\nNorth,100\nSouth,200\n"), "text/csv")},
    )
    assert r3.status_code == 201
    ds_id = r3.json()["id"]

    # Error response for bad SQL must NOT leak server filesystem path
    bad_q = client.post(f"/api/datasets/{ds_id}/query", json={"sql": "SELECT nonexistent_col FROM data"})
    assert bad_q.status_code == 400
    detail = bad_q.json()["detail"]
    assert ds_id not in detail
    assert "uploads" not in detail.lower()
