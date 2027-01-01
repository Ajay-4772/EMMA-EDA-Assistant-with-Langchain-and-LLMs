import json
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.core.audit import record_audit
from app.core.security import get_current_user
from app.db.connection import get_db
from app.db.models import Dataset, User, Workspace
from app.engines.connectors import PostgresReadOnlyConnector, list_connectors_catalog
from app.engines.duckdb_engine import QuerySafetyError, execute_sandboxed_query, profile_and_scan_gaps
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


@router.get("/connectors")
def get_connectors(current_user: User = Depends(get_current_user)) -> dict:
    return {"connectors": list_connectors_catalog()}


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
        profile, gaps = profile_and_scan_gaps(saved_path)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not process dataset: {exc}") from exc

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
    try:
        res = execute_sandboxed_query(Path(ds.file_path), payload.sql)
    except QuerySafetyError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Query failed: {exc}") from exc
    return {
        "sql": res.sql,
        "columns": res.columns,
        "rows": res.rows,
        "row_count": res.row_count,
        "truncated": res.truncated,
    }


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
    db.delete(ds)
    db.commit()
    record_audit(db, action="dataset.delete", target_type="dataset", target_id=dataset_id, owner_id=current_user.id)
    return {"ok": True}
