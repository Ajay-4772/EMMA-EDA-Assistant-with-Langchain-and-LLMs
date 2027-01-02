"""Tests for deterministic Dataset -> Executive Dashboard generation, export formats, and tenant isolation."""

from fastapi.testclient import TestClient

from app.main import app


def test_dataset_dashboard_exports_and_isolation():
    owner = TestClient(app)
    other = TestClient(app)

    owner.post("/api/auth/signup", json={"name": "DashOwner", "email": "dash-owner@example.com", "password": "Password123!"})
    other.post("/api/auth/signup", json={"name": "DashOther", "email": "dash-other@example.com", "password": "Password123!"})

    ws_id = owner.get("/api/workspaces").json()["workspaces"][0]["id"]
    csv_bytes = (
        "product,category,quantity,total_amount,order_date\n"
        "Phone,Electronics,2,1200,2026-01-01\n"
        "Laptop,Electronics,1,1500,2026-01-02\n"
        "Watch,Wearables,3,600,2026-01-03\n"
        "Tablet,Electronics,2,800,2026-01-04\n"
        "Band,Wearables,4,400,2026-01-05\n"
        "Phone,Electronics,1,600,2026-01-06\n"
    ).encode("utf-8")

    up = owner.post(
        "/api/datasets/upload",
        data={"workspace_id": ws_id},
        files={"file": ("sales_dash.csv", csv_bytes, "text/csv")},
    )
    assert up.status_code == 201, up.text
    ds_id = up.json()["id"]

    # Dashboard JSON
    dash = owner.get(f"/api/datasets/{ds_id}/dashboard")
    assert dash.status_code == 200, dash.text
    body = dash.json()
    assert body["row_count"] == 6
    assert len(body["kpis"]) >= 3
    assert len(body["charts"]) >= 2
    assert len(body["takeaways"]) >= 1
    assert len(body["column_summary"]) == 5

    # Export formats: HTML, JSON, CSV
    html_exp = owner.get(f"/api/datasets/{ds_id}/dashboard/export?fmt=html")
    assert html_exp.status_code == 200
    assert "text/html" in html_exp.headers["content-type"]
    assert "sales_dash.csv" in html_exp.text
    assert "Key Takeaways" in html_exp.text

    json_exp = owner.get(f"/api/datasets/{ds_id}/dashboard/export?fmt=json")
    assert json_exp.status_code == 200
    assert "application/json" in json_exp.headers["content-type"]
    assert json_exp.json()["row_count"] == 6

    csv_exp = owner.get(f"/api/datasets/{ds_id}/dashboard/export?fmt=csv")
    assert csv_exp.status_code == 200
    assert "text/csv" in csv_exp.headers["content-type"]
    assert "total_amount" in csv_exp.text

    # Cross-tenant isolation: another user cannot access dashboard or exports
    assert other.get(f"/api/datasets/{ds_id}/dashboard").status_code == 404
    assert other.get(f"/api/datasets/{ds_id}/dashboard/export?fmt=html").status_code == 404
    assert other.get(f"/api/datasets/{ds_id}/dashboard/export?fmt=csv").status_code == 404
