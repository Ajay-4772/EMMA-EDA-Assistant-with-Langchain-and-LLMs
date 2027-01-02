"""Phase 6 & 7 tests: PostgreSQL connector redaction/read-only guard & streaming hardening."""

from fastapi.testclient import TestClient

from app.engines.connectors import PostgresReadOnlyConnector
from app.engines.streaming import get_stream_window_stats, ingest_event
from app.main import app


def test_postgres_connector_redacts_credentials_in_repr():
    conn = PostgresReadOnlyConnector("postgresql://alice:supersecret@db.internal:5432/analytics")
    rep = repr(conn)
    assert "supersecret" not in rep
    assert "alice" not in rep
    assert "[REDACTED]" in rep


def test_stream_zero_variance_and_insufficient_samples_produce_no_false_anomalies():
    sid = "hardening-edge-stream"
    for _ in range(3):
        ingest_event(sid, {"metric": "latency", "value": 100.0})
    stats_low = get_stream_window_stats(sid, window_minutes=60, min_samples=5)
    assert stats_low["anomalies"] == []

    # Constant values -> zero variance -> zero anomalies
    for _ in range(5):
        ingest_event(sid, {"metric": "latency", "value": 100.0})
    stats_flat = get_stream_window_stats(sid, window_minutes=60, min_samples=5)
    assert stats_flat["anomalies"] == []
    assert stats_flat["anomaly_config"]["z_threshold"] == 2.5


def test_stream_ingest_rejects_oversized_payload_and_bad_token():
    client = TestClient(app)
    client.post("/api/auth/signup", json={"name": "StreamU", "email": "streamu@example.com", "password": "Password123!"})
    ws_id = client.get("/api/workspaces").json()["workspaces"][0]["id"]
    stream = client.post("/api/streams", json={"workspace_id": ws_id, "name": "Ops"}).json()

    # Bad token rejected
    bad = client.post(
        f"/api/streams/{stream['id']}/ingest",
        headers={"X-Stream-Token": "wrong"},
        json={"metric": "cpu", "value": 12.0},
    )
    assert bad.status_code == 401

    # Oversized >64 KB payload rejected
    big = client.post(
        f"/api/streams/{stream['id']}/ingest",
        headers={"X-Stream-Token": stream["ingest_token"]},
        json={"metric": "cpu", "value": 12.0, "blob": "x" * 70_000},
    )
    assert big.status_code == 413

    # Normal event accepted
    ok = client.post(
        f"/api/streams/{stream['id']}/ingest",
        headers={"X-Stream-Token": stream["ingest_token"]},
        json={"metric": "cpu", "value": 12.0},
    )
    assert ok.status_code == 200
    assert ok.json()["ok"] is True

    # Cross-user stream isolation
    other = TestClient(app)
    other.post("/api/auth/signup", json={"name": "OtherU", "email": "otheru@example.com", "password": "Password123!"})
    assert other.get(f"/api/streams/{stream['id']}/stats").status_code == 404

    # Verify token is stored hashed at rest and not returned on list
    from app.db.connection import SessionLocal
    from app.db.models import StreamSource

    db = SessionLocal()
    try:
        stored = db.get(StreamSource, stream["id"])
        assert stored is not None
        assert stored.ingest_token != stream["ingest_token"]
        assert len(stored.ingest_token) == 64
    finally:
        db.close()

    listed = client.get(f"/api/workspaces/{ws_id}/streams").json()["streams"]
    assert listed[0]["ingest_token"] == ""
    assert listed[0]["token_configured"] is True
