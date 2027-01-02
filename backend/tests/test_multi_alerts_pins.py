"""Tests for multi-dataset DuckDB joins, quality alert history/regressions, and custom pinned dashboards."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.engines.duckdb_engine import QuerySafetyError, execute_sandboxed_multi_query
from app.main import app


def test_multi_dataset_duckdb_join_and_table_isolation(tmp_path: Path):
    q1 = tmp_path / "q1.csv"
    q2 = tmp_path / "q2.csv"
    q1.write_text("product,revenue\nPhone,100\nLaptop,300\n", encoding="utf-8")
    q2.write_text("product,revenue\nPhone,150\nLaptop,400\n", encoding="utf-8")

    res = execute_sandboxed_multi_query(
        {"data": q1, "data_2": q2},
        "SELECT data.product, data.revenue AS q1_rev, data_2.revenue AS q2_rev "
        "FROM data JOIN data_2 ON data.product = data_2.product ORDER BY data.product",
    )
    assert res.row_count == 2
    assert res.rows[0]["q1_rev"] == 300
    assert res.rows[0]["q2_rev"] == 400

    # Unauthorized third table must be blocked by SQLGlot AST
    with pytest.raises(QuerySafetyError):
        execute_sandboxed_multi_query({"data": q1, "data_2": q2}, "SELECT * FROM data_3")


def test_quality_history_workspace_scan_and_isolation():
    owner = TestClient(app)
    other = TestClient(app)

    owner.post("/api/auth/signup", json={"name": "AlertOwner", "email": "alert-owner@example.com", "password": "Password123!"})
    other.post("/api/auth/signup", json={"name": "AlertOther", "email": "alert-other@example.com", "password": "Password123!"})

    ws_id = owner.get("/api/workspaces").json()["workspaces"][0]["id"]
    csv_bytes = b"item,val\nA,10\nB,20\nC,30\n"
    up = owner.post(
        "/api/datasets/upload",
        data={"workspace_id": ws_id},
        files={"file": ("clean_q.csv", csv_bytes, "text/csv")},
    )
    assert up.status_code == 201
    ds_id = up.json()["id"]

    # First check records baseline
    c1 = owner.post(f"/api/datasets/{ds_id}/quality-check", json={})
    assert c1.status_code == 200
    assert c1.json()["prev_health_score"] is None
    assert c1.json()["regression"] is False

    # Second check compares against previous baseline
    c2 = owner.post(f"/api/datasets/{ds_id}/quality-check", json={"min_health_score": 101.0})
    assert c2.status_code == 200
    assert c2.json()["status"] == "alert"
    assert c2.json()["regression"] is True
    assert c2.json()["prev_health_score"] is not None

    # History endpoint returns both snapshots
    hist = owner.get(f"/api/datasets/{ds_id}/quality-history")
    assert hist.status_code == 200
    assert len(hist.json()["history"]) == 2

    # Workspace scan re-runs checks across all datasets in workspace
    scan = owner.post(f"/api/workspaces/{ws_id}/quality-scan")
    assert scan.status_code == 200
    assert scan.json()["scanned"] >= 1

    # Cross-tenant isolation
    assert other.get(f"/api/datasets/{ds_id}/quality-history").status_code == 404
    assert other.post(f"/api/workspaces/{ws_id}/quality-scan").status_code == 404


def test_pinned_dashboard_crud_and_isolation():
    owner = TestClient(app)
    other = TestClient(app)

    owner.post("/api/auth/signup", json={"name": "PinOwner", "email": "pin-owner@example.com", "password": "Password123!"})
    other.post("/api/auth/signup", json={"name": "PinOther", "email": "pin-other@example.com", "password": "Password123!"})

    ws_id = owner.get("/api/workspaces").json()["workspaces"][0]["id"]
    chart = {"type": "bar", "title": "Revenue", "x": "product", "y": "rev", "data": [{"product": "A", "rev": 10}]}
    created = owner.post(
        f"/api/workspaces/{ws_id}/pins",
        json={"title": "Top Revenue Chart", "item_type": "chart", "chart": chart},
    )
    assert created.status_code == 201
    pin_id = created.json()["id"]

    listed = owner.get(f"/api/workspaces/{ws_id}/pins")
    assert listed.status_code == 200
    assert len(listed.json()["pins"]) == 1
    assert listed.json()["pins"][0]["title"] == "Top Revenue Chart"

    # Cross-tenant isolation
    assert other.get(f"/api/workspaces/{ws_id}/pins").status_code == 404
    assert other.delete(f"/api/pins/{pin_id}").status_code == 404

    # Owner can unpin
    assert owner.delete(f"/api/pins/{pin_id}").status_code == 200
    assert owner.get(f"/api/workspaces/{ws_id}/pins").json()["pins"] == []
