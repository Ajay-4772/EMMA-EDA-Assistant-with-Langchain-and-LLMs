"""Phase 10 tests: Deterministic dataset quality & threshold monitoring endpoint."""

from io import BytesIO

from fastapi.testclient import TestClient

from app.main import app


def test_quality_check_pass_alert_and_isolation():
    client = TestClient(app)
    client.post("/api/auth/signup", json={"name": "QualU", "email": "qualu@example.com", "password": "Password123!"})
    ws_id = client.get("/api/workspaces").json()["workspaces"][0]["id"]

    # Clean dataset -> passes thresholds
    clean_csv = b"id,revenue\n1,100\n2,200\n3,300\n4,400\n"
    r_clean = client.post(
        "/api/datasets/upload",
        data={"workspace_id": ws_id},
        files={"file": ("clean.csv", BytesIO(clean_csv), "text/csv")},
    )
    assert r_clean.status_code == 201
    clean_id = r_clean.json()["id"]

    q_ok = client.post(f"/api/datasets/{clean_id}/quality-check", json={"min_health_score": 90.0})
    assert q_ok.status_code == 200
    assert q_ok.json()["status"] == "pass"
    assert q_ok.json()["alerts"] == []

    # Dirty dataset (high missingness + duplicate row) -> triggers alerts
    dirty_csv = b"id,revenue\n1,\n1,\n2,\n3,100\n"
    r_dirty = client.post(
        "/api/datasets/upload",
        data={"workspace_id": ws_id},
        files={"file": ("dirty.csv", BytesIO(dirty_csv), "text/csv")},
    )
    assert r_dirty.status_code == 201
    dirty_id = r_dirty.json()["id"]

    q_alert = client.post(
        f"/api/datasets/{dirty_id}/quality-check",
        json={"max_missing_percent": 10.0, "max_duplicate_percent": 2.0, "min_health_score": 85.0},
    )
    assert q_alert.status_code == 200
    body = q_alert.json()
    assert body["status"] == "alert"
    assert len(body["alerts"]) >= 2

    # Cross-user isolation
    other = TestClient(app)
    other.post("/api/auth/signup", json={"name": "OtherQ", "email": "otherq@example.com", "password": "Password123!"})
    assert other.post(f"/api/datasets/{dirty_id}/quality-check", json={}).status_code == 404
