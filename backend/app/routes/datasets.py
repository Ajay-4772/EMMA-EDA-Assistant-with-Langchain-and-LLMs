import hashlib
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile, status
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.config import settings
from app.core.audit import record_audit
from app.core.cache import query_cache
from app.core.security import get_current_user
from app.db.connection import get_db
from app.db.models import Dataset, QualityAlert, User, Workspace
from app.engines.connectors import PostgresReadOnlyConnector, list_connectors_catalog
from app.engines.dashboard_builder import build_dataset_dashboard, render_dashboard_html
from app.engines.duckdb_engine import (
    EngineBusyError,
    QuerySafetyError,
    QueryTimeoutError,
    execute_sandboxed_query,
    profile_and_scan_gaps,
    run_instant_eda,
)
from app.engines.storage_router import (
    delete_file_from_remote,
    ensure_local_copy,
    list_storage_providers,
    optimize_to_parquet,
    upload_file_with_failover,
)
from app.engines.text_analyzer import analyze_unstructured_text, save_structured_rows_csv
from app.services.data_store import save_upload_stream

router = APIRouter(tags=["datasets"])


class SqlQueryRequest(BaseModel):
    sql: str


class PostgresConnectRequest(BaseModel):
    connection_url: str


class PostgresQueryRequest(BaseModel):
    connection_url: str
    sql: str
    max_rows: int = 200


class AnalyzeTextRequest(BaseModel):
    workspace_id: str
    name: str = "logs_analysis"
    text: str
    save_as_dataset: bool = True


class QualityCheckRequest(BaseModel):
    max_missing_percent: float = 10.0
    max_duplicate_percent: float = 2.0
    min_health_score: float = 80.0


def serialize_dataset(ds: Dataset, include_profile: bool = False) -> dict:
    data = {
        "id": ds.id,
        "workspace_id": ds.workspace_id,
        "name": ds.name,
        "source_type": ds.source_type,
        "file_format": ds.file_format,
        "row_count": ds.row_count,
        "column_count": ds.column_count,
        "health_score": ds.health_score,
        "created_at": ds.created_at.isoformat(),
    }
    if include_profile:
        data["profile"] = json.loads(ds.profile_json or "{}")
        data["gaps"] = json.loads(ds.gaps_json or "[]")
    return data


def _dataset_storage_ref(ds: Dataset) -> tuple[str | None, str | None]:
    try:
        profile = json.loads(ds.profile_json or "{}")
        storage = profile.get("storage") or {}
        key = storage.get("object_key")
        provider = storage.get("provider")
        return (str(key) if key else None, str(provider) if provider else None)
    except Exception:
        return (None, None)


@router.get("/connectors")
def get_connectors(current_user: User = Depends(get_current_user)) -> dict:
    return {"connectors": list_connectors_catalog()}


@router.get("/storage/providers")
def get_storage_providers(current_user: User = Depends(get_current_user)) -> dict:
    """List pooled free-tier storage providers and auto-Parquet compression metadata."""
    return list_storage_providers()


@router.post("/connectors/postgres/test")
def test_postgres_connector(
    payload: PostgresConnectRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    """Validate a PostgreSQL read-only connection without persisting raw credentials."""
    try:
        connector = PostgresReadOnlyConnector(payload.connection_url)
        result = connector.test_connection()
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"PostgreSQL connection failed: {type(exc).__name__}") from exc

    record_audit(
        db,
        action="connector.postgres.test",
        target_type="connector",
        target_id="postgres",
        owner_id=current_user.id,
        detail={"table_count": result["table_count"]},
    )
    return result


@router.post("/connectors/postgres/query")
def query_postgres_connector(
    payload: PostgresQueryRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    """Execute a read-only SELECT/WITH SQL pushdown query against PostgreSQL."""
    try:
        connector = PostgresReadOnlyConnector(payload.connection_url)
        result = connector.execute_readonly(payload.sql, max_rows=payload.max_rows)
    except (ValueError, QuerySafetyError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"PostgreSQL query failed: {type(exc).__name__}") from exc

    record_audit(
        db,
        action="connector.postgres.query",
        target_type="connector",
        target_id="postgres",
        owner_id=current_user.id,
        detail={"row_count": result["row_count"]},
    )
    return result


@router.post("/datasets/analyze-text", status_code=status.HTTP_201_CREATED)
def analyze_text_endpoint(
    payload: AnalyzeTextRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    """Extract structured signals from raw logs, tickets, or notes and optionally save as a DuckDB dataset."""
    ws = db.query(Workspace).filter(Workspace.id == payload.workspace_id, Workspace.owner_id == current_user.id).first()
    if not ws:
        raise HTTPException(status_code=404, detail="Workspace not found.")
    raw = payload.text.strip()
    if not raw:
        raise HTTPException(status_code=400, detail="Text content cannot be empty.")
    if len(raw) > 5_000_000:
        raise HTTPException(status_code=400, detail="Text exceeds 5 MB limit.")

    summary = analyze_unstructured_text(raw)
    rows = summary.pop("structured_rows")
    saved_dataset: dict | None = None

    if payload.save_as_dataset and rows:
        ds_id = str(uuid.uuid4())
        dest = settings.uploads_dir / f"{ds_id}.csv"
        save_structured_rows_csv(rows, dest)
        sha256 = hashlib.sha256(dest.read_bytes()).hexdigest()
        profile, gaps = profile_and_scan_gaps(dest)
        safe_name = (payload.name.strip() or "logs_analysis")
        if not safe_name.endswith(".csv"):
            safe_name += ".csv"

        ds = Dataset(
            id=ds_id,
            workspace_id=ws.id,
            owner_id=current_user.id,
            name=safe_name,
            source_type="text_extract",
            file_path=str(dest),
            file_format="csv",
            row_count=profile["row_count"],
            column_count=profile["column_count"],
            health_score=profile["health_score"],
            profile_json=json.dumps(profile),
            gaps_json=json.dumps(gaps),
            sha256=sha256,
        )
        db.add(ds)
        db.commit()
        db.refresh(ds)
        saved_dataset = serialize_dataset(ds, include_profile=True)

        record_audit(
            db,
            action="dataset.analyze_text",
            target_type="dataset",
            target_id=ds.id,
            owner_id=current_user.id,
            detail={"lines": summary["non_empty_lines"], "errors": summary["error_count"]},
        )

    return {"summary": summary, "dataset": saved_dataset}


@router.get("/workspaces/{workspace_id}/datasets")
def list_datasets(
    workspace_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    ws = db.query(Workspace).filter(Workspace.id == workspace_id, Workspace.owner_id == current_user.id).first()
    if not ws:
        raise HTTPException(status_code=404, detail="Workspace not found.")
    rows = (
        db.query(Dataset)
        .filter(Dataset.workspace_id == workspace_id, Dataset.owner_id == current_user.id)
        .order_by(Dataset.created_at.desc())
        .all()
    )
    return {"datasets": [serialize_dataset(d) for d in rows]}


@router.post("/datasets/upload", status_code=status.HTTP_201_CREATED)
async def upload_dataset(
    workspace_id: str = Form(...),
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    ws = db.query(Workspace).filter(Workspace.id == workspace_id, Workspace.owner_id == current_user.id).first()
    if not ws:
        raise HTTPException(status_code=404, detail="Workspace not found.")

    try:
        dataset_id, saved_path, file_format, sha256 = await save_upload_stream(file)
        # Deduplicate identical files within the same workspace so quick/menu uploads never duplicate rows.
        existing = (
            db.query(Dataset)
            .filter(
                Dataset.workspace_id == ws.id,
                Dataset.owner_id == current_user.id,
                Dataset.sha256 == sha256,
            )
            .first()
        )
        if existing:
            saved_path.unlink(missing_ok=True)
            return serialize_dataset(existing, include_profile=True)

        saved_path, file_format, storage_meta = optimize_to_parquet(saved_path)
        profile, gaps = profile_and_scan_gaps(saved_path)
        r2_key = f"workspaces/{ws.id}/datasets/{dataset_id}.{file_format}"
        remote_meta = upload_file_with_failover(saved_path, r2_key)
        storage_meta.update(remote_meta)
        profile["storage"] = storage_meta
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except QueryTimeoutError as exc:
        raise HTTPException(status_code=504, detail=str(exc)) from exc
    except EngineBusyError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Could not process dataset. Check file format and encoding.") from exc

    ds = Dataset(
        id=dataset_id,
        workspace_id=ws.id,
        owner_id=current_user.id,
        name=file.filename or f"dataset.{file_format}",
        source_type="file",
        file_path=str(saved_path),
        file_format=file_format,
        row_count=profile["row_count"],
        column_count=profile["column_count"],
        health_score=profile["health_score"],
        profile_json=json.dumps(profile),
        gaps_json=json.dumps(gaps),
        sha256=sha256,
    )
    db.add(ds)
    db.commit()
    db.refresh(ds)
    record_audit(
        db,
        action="dataset.upload",
        target_type="dataset",
        target_id=ds.id,
        owner_id=current_user.id,
        detail={"name": ds.name, "rows": ds.row_count, "sha256": sha256},
    )
    return serialize_dataset(ds, include_profile=True)


@router.get("/datasets/{dataset_id}")
def get_dataset(
    dataset_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    ds = db.query(Dataset).filter(Dataset.id == dataset_id, Dataset.owner_id == current_user.id).first()
    if not ds:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    return serialize_dataset(ds, include_profile=True)


@router.post("/datasets/{dataset_id}/eda")
def run_dataset_eda(
    dataset_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    """Compute instant, zero-LLM-cost statistical EDA in DuckDB (cached)."""
    ds = db.query(Dataset).filter(Dataset.id == dataset_id, Dataset.owner_id == current_user.id).first()
    if not ds:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    cache_key = query_cache.make_key("eda", ds.id, ds.sha256)
    cached = query_cache.get(cache_key)
    if cached is not None:
        return cached
    try:
        obj_key, obj_provider = _dataset_storage_ref(ds)
        local_path = ensure_local_copy(Path(ds.file_path), obj_key, obj_provider)
        report = run_instant_eda(local_path)
    except QueryTimeoutError as exc:
        raise HTTPException(status_code=504, detail=str(exc)) from exc
    except EngineBusyError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail="EDA could not be completed for this dataset.") from exc
    query_cache.set(cache_key, report)
    record_audit(db, action="dataset.eda", target_type="dataset", target_id=ds.id, owner_id=current_user.id)
    return report


@router.post("/datasets/{dataset_id}/query")
def query_dataset(
    dataset_id: str,
    payload: SqlQueryRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    ds = db.query(Dataset).filter(Dataset.id == dataset_id, Dataset.owner_id == current_user.id).first()
    if not ds:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    cache_key = query_cache.make_key("sql", ds.id, ds.sha256, payload.sql.strip())
    cached = query_cache.get(cache_key)
    if cached is not None:
        return cached
    try:
        obj_key, obj_provider = _dataset_storage_ref(ds)
        local_path = ensure_local_copy(Path(ds.file_path), obj_key, obj_provider)
        res = execute_sandboxed_query(local_path, payload.sql)
    except QuerySafetyError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except QueryTimeoutError as exc:
        raise HTTPException(status_code=504, detail=str(exc)) from exc
    except EngineBusyError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Query execution failed. Verify column names and SQL syntax.") from exc
    out = {
        "sql": res.sql,
        "columns": res.columns,
        "rows": res.rows,
        "row_count": res.row_count,
        "truncated": res.truncated,
    }
    query_cache.set(cache_key, out)
    return out


@router.post("/datasets/{dataset_id}/quality-check")
def run_quality_check(
    dataset_id: str,
    payload: QualityCheckRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    """Deterministic zero-LLM-token data quality & KPI threshold check (cron/UI ready)."""
    ds = db.query(Dataset).filter(Dataset.id == dataset_id, Dataset.owner_id == current_user.id).first()
    if not ds:
        raise HTTPException(status_code=404, detail="Dataset not found.")

    try:
        obj_key, obj_provider = _dataset_storage_ref(ds)
        local_path = ensure_local_copy(Path(ds.file_path), obj_key, obj_provider)
        profile, gaps = profile_and_scan_gaps(local_path)
    except QueryTimeoutError as exc:
        raise HTTPException(status_code=504, detail=str(exc)) from exc
    except EngineBusyError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Quality check could not be completed for this dataset.") from exc

    missing_pct = float(profile.get("missing_percent", 0.0))
    duplicate_pct = float(profile.get("duplicate_percent", 0.0))
    health_score = float(profile.get("health_score", 100.0))

    alerts: list[dict[str, object]] = []
    if missing_pct > payload.max_missing_percent:
        alerts.append({
            "metric": "missing_percent",
            "actual": missing_pct,
            "threshold": payload.max_missing_percent,
            "message": f"Missing values ({missing_pct}%) exceed threshold ({payload.max_missing_percent}%).",
        })
    if duplicate_pct > payload.max_duplicate_percent:
        alerts.append({
            "metric": "duplicate_percent",
            "actual": duplicate_pct,
            "threshold": payload.max_duplicate_percent,
            "message": f"Duplicate rows ({duplicate_pct}%) exceed threshold ({payload.max_duplicate_percent}%).",
        })
    if health_score < payload.min_health_score:
        alerts.append({
            "metric": "health_score",
            "actual": health_score,
            "threshold": payload.min_health_score,
            "message": f"Health score ({health_score}) is below minimum ({payload.min_health_score}).",
        })

    prev = (
        db.query(QualityAlert)
        .filter(QualityAlert.dataset_id == ds.id, QualityAlert.owner_id == current_user.id)
        .order_by(QualityAlert.checked_at.desc())
        .first()
    )
    prev_health = float(prev.health_score) if prev is not None else None
    delta_health = round(health_score - prev_health, 2) if prev_health is not None else 0.0
    regression = bool((prev_health is not None and health_score < prev_health) or len(alerts) > 0)
    checked_at = datetime.now(timezone.utc)

    alert_row = QualityAlert(
        dataset_id=ds.id,
        owner_id=current_user.id,
        status="alert" if alerts else "pass",
        health_score=health_score,
        prev_health_score=prev_health,
        delta_health=delta_health,
        missing_percent=missing_pct,
        duplicate_percent=duplicate_pct,
        regression=regression,
        alerts_json=json.dumps(alerts),
        checked_at=checked_at,
    )
    db.add(alert_row)
    db.commit()

    result = {
        "dataset_id": ds.id,
        "status": "alert" if alerts else "pass",
        "row_count": profile.get("row_count", 0),
        "missing_percent": missing_pct,
        "duplicate_percent": duplicate_pct,
        "health_score": health_score,
        "prev_health_score": prev_health,
        "delta_health": delta_health,
        "regression": regression,
        "alerts": alerts,
        "gap_count": len(gaps),
        "checked_at": checked_at.isoformat(),
    }
    record_audit(
        db,
        action="dataset.quality_check",
        target_type="dataset",
        target_id=ds.id,
        owner_id=current_user.id,
        detail={"status": result["status"], "alert_count": len(alerts), "regression": regression},
    )
    return result


@router.get("/datasets/{dataset_id}/quality-history")
def dataset_quality_history(
    dataset_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    ds = db.query(Dataset).filter(Dataset.id == dataset_id, Dataset.owner_id == current_user.id).first()
    if not ds:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    rows = (
        db.query(QualityAlert)
        .filter(QualityAlert.dataset_id == ds.id, QualityAlert.owner_id == current_user.id)
        .order_by(QualityAlert.checked_at.desc())
        .limit(10)
        .all()
    )
    return {
        "dataset_id": ds.id,
        "history": [
            {
                "id": r.id,
                "status": r.status,
                "health_score": r.health_score,
                "prev_health_score": r.prev_health_score,
                "delta_health": r.delta_health,
                "missing_percent": r.missing_percent,
                "duplicate_percent": r.duplicate_percent,
                "regression": r.regression,
                "alerts": json.loads(r.alerts_json or "[]"),
                "checked_at": r.checked_at.isoformat(),
            }
            for r in rows
        ],
    }


@router.post("/workspaces/{workspace_id}/quality-scan")
def workspace_quality_scan(
    workspace_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    """Re-run deterministic quality checks across all datasets in a workspace (scheduled or manual)."""
    ws = db.query(Workspace).filter(Workspace.id == workspace_id, Workspace.owner_id == current_user.id).first()
    if not ws:
        raise HTTPException(status_code=404, detail="Workspace not found.")
    datasets_list = (
        db.query(Dataset)
        .filter(Dataset.workspace_id == ws.id, Dataset.owner_id == current_user.id)
        .all()
    )
    results = []
    for ds in datasets_list:
        res = run_quality_check(ds.id, QualityCheckRequest(), current_user=current_user, db=db)
        results.append({
            "dataset_id": ds.id,
            "dataset_name": ds.name,
            "status": res["status"],
            "health_score": res["health_score"],
            "regression": res["regression"],
            "alert_count": len(res["alerts"]),
        })
    return {
        "workspace_id": ws.id,
        "scanned": len(results),
        "alerts_found": sum(1 for r in results if r["status"] == "alert" or r["regression"]),
        "results": results,
    }


@router.get("/datasets/{dataset_id}/dashboard")
def get_dataset_dashboard(
    dataset_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    """Build a deterministic, zero-LLM-token executive dashboard from DuckDB (cached)."""
    ds = db.query(Dataset).filter(Dataset.id == dataset_id, Dataset.owner_id == current_user.id).first()
    if not ds:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    cache_key = query_cache.make_key("dashboard", ds.id, ds.sha256)
    cached = query_cache.get(cache_key)
    if cached is not None:
        return cached
    try:
        obj_key, obj_provider = _dataset_storage_ref(ds)
        local_path = ensure_local_copy(Path(ds.file_path), obj_key, obj_provider)
        profile = json.loads(ds.profile_json or "{}")
        gaps = json.loads(ds.gaps_json or "[]")
        dashboard = build_dataset_dashboard(
            local_path,
            dataset_id=ds.id,
            dataset_name=ds.name,
            file_format=ds.file_format,
            profile=profile,
            gaps=gaps,
        )
    except QueryTimeoutError as exc:
        raise HTTPException(status_code=504, detail=str(exc)) from exc
    except EngineBusyError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Could not generate dashboard for this dataset.") from exc
    query_cache.set(cache_key, dashboard)
    record_audit(db, action="dataset.dashboard", target_type="dataset", target_id=ds.id, owner_id=current_user.id)
    return dashboard


@router.get("/datasets/{dataset_id}/dashboard/export")
def export_dataset_dashboard(
    dataset_id: str,
    fmt: str = Query("html", pattern="^(html|json|csv)$"),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Export dataset dashboard as standalone interactive HTML, structured JSON spec, or BI-ready CSV."""
    import csv
    import io

    ds = db.query(Dataset).filter(Dataset.id == dataset_id, Dataset.owner_id == current_user.id).first()
    if not ds:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    safe_name = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in Path(ds.name).stem).strip("_") or "dataset"
    obj_key, obj_provider = _dataset_storage_ref(ds)
    local_path = ensure_local_copy(Path(ds.file_path), obj_key, obj_provider)

    if fmt == "csv":
        res = execute_sandboxed_query(local_path, "SELECT * FROM data", max_rows=50000)
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(res.columns)
        for row in res.rows:
            writer.writerow([row.get(c, "") for c in res.columns])
        record_audit(db, action="dataset.dashboard.export", target_type="dataset", target_id=ds.id, owner_id=current_user.id, detail={"fmt": "csv"})
        return PlainTextResponse(
            content=buf.getvalue(),
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{safe_name}_bi_export.csv"'},
        )

    profile = json.loads(ds.profile_json or "{}")
    gaps = json.loads(ds.gaps_json or "[]")
    dashboard = build_dataset_dashboard(
        local_path,
        dataset_id=ds.id,
        dataset_name=ds.name,
        file_format=ds.file_format,
        profile=profile,
        gaps=gaps,
    )
    record_audit(db, action="dataset.dashboard.export", target_type="dataset", target_id=ds.id, owner_id=current_user.id, detail={"fmt": fmt})

    if fmt == "json":
        return JSONResponse(
            content=dashboard,
            headers={"Content-Disposition": f'attachment; filename="{safe_name}_dashboard.json"'},
        )

    return HTMLResponse(
        content=render_dashboard_html(dashboard),
        headers={"Content-Disposition": f'attachment; filename="{safe_name}_dashboard.html"'},
    )


@router.delete("/datasets/{dataset_id}")
def delete_dataset(
    dataset_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    ds = db.query(Dataset).filter(Dataset.id == dataset_id, Dataset.owner_id == current_user.id).first()
    if not ds:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    path = Path(ds.file_path)
    if path.exists():
        path.unlink(missing_ok=True)
    obj_key, obj_provider = _dataset_storage_ref(ds)
    delete_file_from_remote(obj_key, obj_provider)
    db.delete(ds)
    db.commit()
    record_audit(db, action="dataset.delete", target_type="dataset", target_id=dataset_id, owner_id=current_user.id)
    return {"ok": True}
