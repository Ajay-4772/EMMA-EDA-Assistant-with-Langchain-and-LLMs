import json

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.core.audit import record_audit
from app.core.security import get_current_user
from app.db.connection import get_db
from app.db.models import User, Workspace

router = APIRouter(prefix="/workspaces", tags=["workspaces"])


class KPIItem(BaseModel):
    name: str
    formula: str
    target: str = ""


class WorkspacePayload(BaseModel):
    name: str
    industry: str = ""
    company_summary: str = ""
    kpis: list[KPIItem] = []
    glossary: dict[str, str] = {}
    goals: str = ""
    fiscal_year_start: str = "January"


def serialize_workspace(ws: Workspace) -> dict:
    return {
        "id": ws.id,
        "name": ws.name,
        "industry": ws.industry,
        "company_summary": ws.company_summary,
        "kpis": json.loads(ws.kpis_json or "[]"),
        "glossary": json.loads(ws.glossary_json or "{}"),
        "goals": ws.goals,
        "fiscal_year_start": ws.fiscal_year_start,
        "updated_at": ws.updated_at.isoformat(),
    }


@router.get("")
def list_workspaces(current_user: User = Depends(get_current_user), db: Session = Depends(get_db)) -> dict:
    rows = (
        db.query(Workspace)
        .filter(Workspace.owner_id == current_user.id)
        .order_by(Workspace.updated_at.desc())
        .all()
    )
    return {"workspaces": [serialize_workspace(w) for w in rows]}


@router.post("", status_code=status.HTTP_201_CREATED)
def create_workspace(
    payload: WorkspacePayload,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    ws = Workspace(
        owner_id=current_user.id,
        name=payload.name.strip() or "Untitled Workspace",
        industry=payload.industry.strip(),
        company_summary=payload.company_summary.strip(),
        kpis_json=json.dumps([k.model_dump() for k in payload.kpis]),
        glossary_json=json.dumps(payload.glossary),
        goals=payload.goals.strip(),
        fiscal_year_start=payload.fiscal_year_start.strip() or "January",
    )
    db.add(ws)
    db.commit()
    db.refresh(ws)
    record_audit(
        db,
        action="workspace.create",
        target_type="workspace",
        target_id=ws.id,
        owner_id=current_user.id,
        detail={"name": ws.name},
    )
    return serialize_workspace(ws)


@router.put("/{workspace_id}")
def update_workspace(
    workspace_id: str,
    payload: WorkspacePayload,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    ws = (
        db.query(Workspace)
        .filter(Workspace.id == workspace_id, Workspace.owner_id == current_user.id)
        .first()
    )
    if not ws:
        raise HTTPException(status_code=404, detail="Workspace not found.")
    ws.name = payload.name.strip() or ws.name
    ws.industry = payload.industry.strip()
    ws.company_summary = payload.company_summary.strip()
    ws.kpis_json = json.dumps([k.model_dump() for k in payload.kpis])
    ws.glossary_json = json.dumps(payload.glossary)
    ws.goals = payload.goals.strip()
    ws.fiscal_year_start = payload.fiscal_year_start.strip() or "January"
    db.commit()
    db.refresh(ws)
    record_audit(
        db,
        action="workspace.update",
        target_type="workspace",
        target_id=ws.id,
        owner_id=current_user.id,
        detail={"name": ws.name},
    )
    return serialize_workspace(ws)
