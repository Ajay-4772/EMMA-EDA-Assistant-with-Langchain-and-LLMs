import csv
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.core.audit import record_audit, verify_audit_chain
from app.core.security import hash_password, verify_password
from app.db.connection import Base, SessionLocal, engine
from app.db.models import AuditLog
from app.engines.duckdb_engine import (
    QuerySafetyError,
    execute_sandboxed_query,
    profile_and_scan_gaps,
    validate_readonly_sql,
)
from app.engines.streaming import get_stream_window_stats, ingest_event
from app.main import app


@pytest.fixture(autouse=True)
def reset_db():
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    yield


def _make_sample_csv(tmp_path: Path) -> Path:
    path = tmp_path / "sales.csv"
    rows = [
        ["region", "category", "revenue", "notes", "constant_col"],
        ["North", "SaaS", 100, "ok", "v1"],
        ["North", "SaaS", 100, "ok", "v1"],  # duplicate row
        ["South", "Hardware", 120, None, "v1"],
        ["East", "SaaS", 110, None, "v1"],
        ["West", "Services", 105, None, "v1"],
    ]
    # Add 20 normal rows + 2 extreme outliers to trigger IQR gap detection
    for i in range(20):
        rows.append(["North" if i % 2 == 0 else "South", "SaaS", 100 + (i % 5), None, "v1"])
    rows.append(["East", "Enterprise", 5000, "whale", "v1"])
    rows.append(["West", "Enterprise", 6000, "whale", "v1"])

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerows(rows)
    return path


def test_sql_sandbox_blocks_dangerous_queries():
    assert validate_readonly_sql("SELECT region, SUM(revenue) FROM data GROUP BY region;")
    assert validate_readonly_sql("WITH t AS (SELECT * FROM data) SELECT * FROM t")

    bad_queries = [
        "DROP TABLE data",
        "DELETE FROM data WHERE 1=1",
        "COPY data TO '/tmp/evil.csv'",
        "SELECT * FROM read_csv_auto('/etc/passwd')",
        "SELECT * FROM data; DROP TABLE data",
        "SELECT * FROM data -- comment",
        "PRAGMA database_list",
        "ATTACH '/tmp/x.db' AS x",
    ]
    for q in bad_queries:
        with pytest.raises(QuerySafetyError):
            validate_readonly_sql(q)


def test_duckdb_profile_and_gap_scanner(tmp_path: Path):
    csv_path = _make_sample_csv(tmp_path)
    profile, gaps = profile_and_scan_gaps(csv_path)

    assert profile["row_count"] == 27
    assert profile["duplicate_rows"] == 11
    assert profile["health_score"] < 100

    categories = {g["category"] for g in gaps}
    assert "missing_data" in categories
    assert "low_signal" in categories
    assert "duplicates" in categories
    assert "outliers" in categories

    res = execute_sandboxed_query(csv_path, "SELECT region, COUNT(*) AS cnt FROM data GROUP BY region ORDER BY cnt DESC")
    assert res.row_count == 4
    assert res.columns == ["region", "cnt"]


def test_password_hashing():
    hashed = hash_password("StrongPass123!")
    assert verify_password("StrongPass123!", hashed)
    assert not verify_password("WrongPass123!", hashed)
    assert not verify_password("StrongPass123!", "corrupted")


def test_audit_log_hash_chain_detects_tampering():
    db = SessionLocal()
    try:
        record_audit(db, action="user.signup", target_type="user", target_id="u1", owner_id="u1")
        record_audit(db, action="dataset.upload", target_type="dataset", target_id="d1", owner_id="u1")
        assert verify_audit_chain(db)["valid"] is True

        # Tamper with first row
        first = db.query(AuditLog).order_by(AuditLog.id.asc()).first()
        first.action = "tampered.action"
        db.commit()

        check = verify_audit_chain(db)
        assert check["valid"] is False
        assert check["broken_at_id"] == first.id
    finally:
        db.close()


def test_streaming_window_and_anomaly_detection():
    stream_id = "test-stream-001"
    for v in [10, 11, 9, 10, 10, 11, 9, 10, 10, 10, 11, 9, 10]:
        ingest_event(stream_id, {"metric": "latency_ms", "value": v})
    ingest_event(stream_id, {"metric": "latency_ms", "value": 250})

    stats = get_stream_window_stats(stream_id, window_minutes=60)
    assert stats["event_count"] >= 14
    assert len(stats["anomalies"]) >= 1
    assert stats["anomalies"][0]["value"] == 250


def test_cross_tenant_isolation_and_upload(tmp_path: Path):
    client_a = TestClient(app)
    client_b = TestClient(app)

    r_a = client_a.post("/api/auth/signup", json={"name": "Alice", "email": "alice@example.com", "password": "Password123!"})
    assert r_a.status_code == 201
    ws_a = client_a.get("/api/workspaces").json()["workspaces"][0]["id"]

    r_b = client_b.post("/api/auth/signup", json={"name": "Bob", "email": "bob@example.com", "password": "Password123!"})
    assert r_b.status_code == 201

    # Bob cannot read or modify Alice's workspace
    assert client_b.put(f"/api/workspaces/{ws_a}", json={"name": "Hacked"}).status_code == 404
    assert client_b.get(f"/api/workspaces/{ws_a}/datasets").status_code == 404

    # Alice uploads a CSV
    csv_path = _make_sample_csv(tmp_path)
    with csv_path.open("rb") as f:
        up = client_a.post(
            "/api/datasets/upload",
            data={"workspace_id": ws_a},
            files={"file": ("sales.csv", f, "text/csv")},
        )
    assert up.status_code == 201
    ds_id = up.json()["id"]

    # Bob cannot read, query, or delete Alice's dataset
    assert client_b.get(f"/api/datasets/{ds_id}").status_code == 404
    assert client_b.post(f"/api/datasets/{ds_id}/query", json={"sql": "SELECT * FROM data"}).status_code == 404
    assert client_b.delete(f"/api/datasets/{ds_id}").status_code == 404

    # Alice can query her own dataset safely, and SQL injection/DDL is blocked
    ok_q = client_a.post(f"/api/datasets/{ds_id}/query", json={"sql": "SELECT COUNT(*) AS n FROM data"})
    assert ok_q.status_code == 200
    assert ok_q.json()["rows"][0]["n"] == 27

    bad_q = client_a.post(f"/api/datasets/{ds_id}/query", json={"sql": "DROP TABLE data"})
    assert bad_q.status_code == 400


def test_decision_memo_export_and_chat_delete_isolation():
    client_a = TestClient(app)
    client_b = TestClient(app)

    client_a.post("/api/auth/signup", json={"name": "Alice", "email": "alice2@example.com", "password": "Password123!"})
    ws_a = client_a.get("/api/workspaces").json()["workspaces"][0]["id"]
    client_b.post("/api/auth/signup", json={"name": "Bob", "email": "bob2@example.com", "password": "Password123!"})

    chat_res = client_a.post("/api/chats", json={"workspace_id": ws_a, "title": "Q1 Revenue Review"})
    assert chat_res.status_code == 201
    chat_id = chat_res.json()["id"]

    # Export works for owner and returns Markdown Decision Memo
    export_a = client_a.get(f"/api/chats/{chat_id}/export")
    assert export_a.status_code == 200
    assert "# Decision Memo: Q1 Revenue Review" in export_a.text
    assert "text/markdown" in export_a.headers["content-type"]

    # Cross-tenant isolation: Bob cannot export or delete Alice's chat
    assert client_b.get(f"/api/chats/{chat_id}/export").status_code == 404
    assert client_b.delete(f"/api/chats/{chat_id}").status_code == 404

    # Owner can delete chat
    assert client_a.delete(f"/api/chats/{chat_id}").status_code == 200
    assert client_a.get(f"/api/chats/{chat_id}").status_code == 404


def test_postgres_connector_rejects_bad_urls_and_unsafe_sql():
    client = TestClient(app)
    client.post("/api/auth/signup", json={"name": "PgUser", "email": "pg@example.com", "password": "Password123!"})

    # Non-postgres URLs rejected
    bad_url = client.post("/api/connectors/postgres/test", json={"connection_url": "sqlite:///etc/passwd"})
    assert bad_url.status_code == 400

    # DDL/DML rejected before attempting network connection
    bad_sql = client.post(
        "/api/connectors/postgres/query",
        json={"connection_url": "postgresql://user:pass@localhost:5432/db", "sql": "DROP TABLE users"},
    )
    assert bad_sql.status_code == 400


def test_unstructured_log_analysis_and_isolation():
    client_a = TestClient(app)
    client_b = TestClient(app)

    client_a.post("/api/auth/signup", json={"name": "LogA", "email": "loga@example.com", "password": "Password123!"})
    ws_a = client_a.get("/api/workspaces").json()["workspaces"][0]["id"]
    client_b.post("/api/auth/signup", json={"name": "LogB", "email": "logb@example.com", "password": "Password123!"})

    sample_logs = "\n".join([
        "2027-01-01T10:00:01Z ERROR Payment timeout order=12345",
        "2027-01-01T10:00:02Z ERROR Payment timeout order=67890",
        "2027-01-01T10:00:03Z WARNING Retry queue growing",
        "2027-01-01T10:00:04Z INFO Health check ok",
    ])

    res = client_a.post(
        "/api/datasets/analyze-text",
        json={"workspace_id": ws_a, "name": "payments_log", "text": sample_logs},
    )
    assert res.status_code == 201
    body = res.json()
    assert body["summary"]["error_count"] == 2
    assert body["summary"]["warn_count"] == 1
    assert body["summary"]["top_signatures"][0]["count"] == 2
    assert body["dataset"]["row_count"] == 4

    # Cross-tenant isolation: Bob cannot analyze into Alice's workspace
    assert client_b.post(
        "/api/datasets/analyze-text",
        json={"workspace_id": ws_a, "name": "hacked", "text": sample_logs},
    ).status_code == 404


def test_instant_eda_report_and_isolation(tmp_path: Path):
    client_a = TestClient(app)
    client_b = TestClient(app)

    client_a.post("/api/auth/signup", json={"name": "EdaA", "email": "edaa@example.com", "password": "Password123!"})
    ws_a = client_a.get("/api/workspaces").json()["workspaces"][0]["id"]
    client_b.post("/api/auth/signup", json={"name": "EdaB", "email": "edab@example.com", "password": "Password123!"})

    csv_path = _make_sample_csv(tmp_path)
    with csv_path.open("rb") as f:
        up = client_a.post(
            "/api/datasets/upload",
            data={"workspace_id": ws_a},
            files={"file": ("sales.csv", f, "text/csv")},
        )
    assert up.status_code == 201
    ds_id = up.json()["id"]

    # Owner gets full instant EDA report
    eda = client_a.post(f"/api/datasets/{ds_id}/eda")
    assert eda.status_code == 200
    body = eda.json()
    assert body["row_count"] == 27
    assert any(c["column"] == "revenue" for c in body["numeric_summary"])
    assert any(c["column"] == "region" for c in body["top_categories"])

    # Cross-tenant isolation
    assert client_b.post(f"/api/datasets/{ds_id}/eda").status_code == 404


def test_audit_verify_endpoint():
    client = TestClient(app)
    assert client.get("/api/auth/audit/verify").status_code == 401
    client.post("/api/auth/signup", json={"name": "AuditU", "email": "audit@example.com", "password": "Password123!"})
    res = client.get("/api/auth/audit/verify")
    assert res.status_code == 200
    assert res.json()["valid"] is True
    assert res.json()["checked"] >= 1


def test_telemetry_security_headers_and_multiformat_exports():
    client = TestClient(app)
    h = client.get("/health")
    assert h.status_code == 200
    assert "x-process-time-ms" in h.headers
    assert h.headers["x-content-type-options"] == "nosniff"
    assert h.headers["x-frame-options"] == "DENY"

    # /api/metrics must reject unauthenticated callers
    m = client.get("/api/metrics")
    assert m.status_code == 401

    client.post("/api/auth/signup", json={"name": "ExpU", "email": "expu@example.com", "password": "Password123!"})
    ws_id = client.get("/api/workspaces").json()["workspaces"][0]["id"]
    chat_id = client.post("/api/chats", json={"workspace_id": ws_id, "title": "Export Test"}).json()["id"]

    j = client.get(f"/api/chats/{chat_id}/export?fmt=json")
    assert j.status_code == 200
    assert j.json()["title"] == "Export Test"

    h_exp = client.get(f"/api/chats/{chat_id}/export?fmt=html")
    assert h_exp.status_code == 200
    assert "<title>EMMA Report" in h_exp.text


def test_request_id_cache_and_firebase_failsafe():
    from app.core.cache import TTLCache

    cache = TTLCache(max_entries=2, ttl_seconds=60)
    cache.set("k1", {"v": 1})
    cache.set("k2", {"v": 2})
    assert cache.get("k1") == {"v": 1}
    # Adding k3 evicts least-recently-used key (k2)
    cache.set("k3", {"v": 3})
    assert cache.get("k2") is None
    assert cache.get("k3") == {"v": 3}

    client = TestClient(app)
    r = client.get("/health")
    assert "x-request-id" in r.headers
    assert client.get("/api/metrics").status_code == 401
    assert cache.stats()["entries"] == 2

    # Firebase endpoint fails safe with 503 when FIREBASE_PROJECT_ID is unset
    fb = client.post("/api/auth/firebase", json={"id_token": "fake"})
    assert fb.status_code == 503


def test_auto_parquet_compression_and_storage_providers(tmp_path: Path):
    from app.engines.storage_router import optimize_to_parquet

    # Create a compressible repetitive CSV (~20 KB)
    big_csv = tmp_path / "orders.csv"
    lines = ["region,category,product,amount,status"]
    for i in range(500):
        lines.append(f"NorthAmerica,EnterpriseSaaS,AnalyticsProPlan,{1000 + (i % 50)},completed")
    big_csv.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")

    final_path, final_fmt, meta = optimize_to_parquet(big_csv)
    assert final_fmt == "parquet"
    assert final_path.exists()
    assert meta["compressed"] is True
    assert meta["savings_percent"] > 50.0
    assert not big_csv.exists()

    # Check storage providers endpoint
    client = TestClient(app)
    client.post("/api/auth/signup", json={"name": "StoreU", "email": "storeu@example.com", "password": "Password123!"})
    res = client.get("/api/storage/providers")
    assert res.status_code == 200
    body = res.json()
    assert body["pooled_free_gb"] == 0.0
    ids = {p["id"] for p in body["providers"]}
    assert {"local", "cloudflare_r2", "backblaze_b2", "supabase_storage"}.issubset(ids)


def test_admin_panel_rbac_and_user_management(monkeypatch):
    from dataclasses import replace

    from app import config
    from app.core import security
    from app.routes import admin as admin_routes, auth as auth_routes

    patched = replace(
        config.settings,
        admin_emails={"boss@example.com"},
        admin_panel_password=None,
    )
    monkeypatch.setattr(config, "settings", patched)
    monkeypatch.setattr(security, "settings", patched)
    monkeypatch.setattr(admin_routes, "settings", patched)
    monkeypatch.setattr(auth_routes, "settings", patched)

    unauth = TestClient(app)
    assert unauth.get("/api/admin/overview").status_code == 401

    # Public signup rejects reserved admin emails
    assert (
        unauth.post("/api/auth/signup", json={"name": "Boss", "email": "boss@example.com", "password": "Password123!"}).status_code
        == 403
    )

    user_client = TestClient(app)
    user_client.post("/api/auth/signup", json={"name": "Normal", "email": "normal@example.com", "password": "Password123!"})
    # User cookie (emma_session) never grants access to admin endpoints
    assert user_client.get("/api/admin/overview").status_code == 401
    assert user_client.get("/api/admin/users").status_code == 401

    # Create admin account in test DB
    from app.core.security import hash_password
    from app.db.models import User, Workspace

    db = SessionLocal()
    try:
        boss = User(email="boss@example.com", name="Boss", password_hash=hash_password("Password123!"), role="ADMIN")
        db.add(boss)
        db.flush()
        db.add(Workspace(owner_id=boss.id, name="Admin Workspace"))
        db.commit()
        admin_id = boss.id
    finally:
        db.close()

    # Public login rejects admin accounts
    public_admin_attempt = TestClient(app)
    assert (
        public_admin_attempt.post("/api/auth/login", json={"email": "boss@example.com", "password": "Password123!"}).status_code
        == 403
    )

    # Dedicated admin login sets isolated emma_admin_session cookie
    admin_client = TestClient(app)
    assert (
        admin_client.post("/api/admin/login", json={"email": "boss@example.com", "password": "Password123!"}).status_code
        == 200
    )
    # Admin session MUST NOT log in on the public app (/api/auth/me)
    assert admin_client.get("/api/auth/me").status_code == 401

    ov = admin_client.get("/api/admin/overview")
    assert ov.status_code == 200
    assert ov.json()["counts"]["users"] == 2
    assert ov.json()["audit_chain"]["valid"] is True

    users = admin_client.get("/api/admin/users").json()["users"]
    normal_id = next(u["id"] for u in users if u["email"] == "normal@example.com")

    # Promote then delete normal user
    assert admin_client.patch(f"/api/admin/users/{normal_id}/role", json={"role": "ADMIN"}).status_code == 200
    assert admin_client.patch(f"/api/admin/users/{admin_id}/role", json={"role": "USER"}).status_code == 400
    assert admin_client.delete(f"/api/admin/users/{admin_id}").status_code == 400
    assert admin_client.delete(f"/api/admin/users/{normal_id}").status_code == 200
    assert admin_client.get("/api/admin/audit-logs").status_code == 200


def test_admin_panel_password_double_lock(monkeypatch):
    from dataclasses import replace

    from app import config
    from app.core import security
    from app.core.security import hash_password
    from app.db.models import User, Workspace
    from app.routes import admin as admin_routes, auth as auth_routes

    patched = replace(
        config.settings,
        admin_emails={"lock@example.com"},
        admin_panel_password="SuperSecretAdmin!99",
    )
    monkeypatch.setattr(config, "settings", patched)
    monkeypatch.setattr(security, "settings", patched)
    monkeypatch.setattr(admin_routes, "settings", patched)
    monkeypatch.setattr(auth_routes, "settings", patched)

    db = SessionLocal()
    try:
        u = User(email="lock@example.com", name="LockAdmin", password_hash=hash_password("Password123!"), role="ADMIN")
        db.add(u)
        db.flush()
        db.add(Workspace(owner_id=u.id, name="Admin Workspace"))
        db.commit()
    finally:
        db.close()

    # Different admin login password stays locked until unlocked
    admin_client = TestClient(app)
    assert (
        admin_client.post("/api/admin/login", json={"email": "lock@example.com", "password": "Password123!"}).status_code
        == 200
    )
    locked = admin_client.get("/api/admin/overview")
    assert locked.status_code == 403
    assert "unlock" in locked.json()["detail"].lower()

    # Wrong unlock password fails with 401
    assert admin_client.post("/api/admin/unlock", json={"password": "wrong"}).status_code == 401

    # Correct unlock password unlocks /api/admin/overview
    assert admin_client.post("/api/admin/unlock", json={"password": "SuperSecretAdmin!99"}).status_code == 200
    assert admin_client.get("/api/admin/overview").status_code == 200

    # Safe bootstrap with matching ADMIN_PANEL_PASSWORD unlocks in one step (no double prompt)
    patched2 = replace(patched, admin_emails={"boot@example.com"})
    monkeypatch.setattr(config, "settings", patched2)
    monkeypatch.setattr(security, "settings", patched2)
    monkeypatch.setattr(admin_routes, "settings", patched2)
    monkeypatch.setattr(auth_routes, "settings", patched2)
    boot_client = TestClient(app)
    assert (
        boot_client.post("/api/admin/login", json={"email": "boot@example.com", "password": "SuperSecretAdmin!99"}).status_code
        == 200
    )
    assert boot_client.get("/api/admin/overview").status_code == 200
    # Still isolated from public user app
    assert boot_client.get("/api/auth/me").status_code == 401










