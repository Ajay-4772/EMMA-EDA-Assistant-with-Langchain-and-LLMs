"""Custom KPI Dashboards API — pin charts, tables, and KPIs from chat onto a saved workspace dashboard."""

import json
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.core.audit import record_audit
from app.core.security import get_current_user
from app.db.connection import get_db
from app.db.models import PinnedItem, User, Workspace

router = APIRouter(tags=["dashboards"])


class PinItemRequest(BaseModel):
    title: str
    item_type: Literal["chart", "table", "kpi"] = "chart"
    chart: dict[str, Any] | None = None
    table: list[dict[str, Any]] | None = None
    value_text: str | None = None
    sub_text: str | None = None
    source_chat_id: str | None = None


def _serialize_pin(p: PinnedItem) -> dict[str, Any]:
    return {
        "id": p.id,
        "workspace_id": p.workspace_id,
        "title": p.title,
        "item_type": p.item_type,
        "chart": json.loads(p.chart_json) if p.chart_json else None,
        "table": json.loads(p.table_json) if p.table_json else None,
        "value_text": p.value_text,
        "sub_text": p.sub_text,
        "source_chat_id": p.source_chat_id,
        "created_at": p.created_at.isoformat(),
    }


@router.get("/workspaces/{workspace_id}/pins")
def list_pinned_items(
    workspace_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    ws = db.query(Workspace).filter(Workspace.id == workspace_id, Workspace.owner_id == current_user.id).first()
    if not ws:
        raise HTTPException(status_code=404, detail="Workspace not found.")
    rows = (
        db.query(PinnedItem)
        .filter(PinnedItem.workspace_id == ws.id, PinnedItem.owner_id == current_user.id)
        .order_by(PinnedItem.created_at.desc())
        .all()
    )
    return {"pins": [_serialize_pin(p) for p in rows]}


@router.post("/workspaces/{workspace_id}/pins", status_code=status.HTTP_201_CREATED)
def create_pinned_item(
    workspace_id: str,
    payload: PinItemRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    ws = db.query(Workspace).filter(Workspace.id == workspace_id, Workspace.owner_id == current_user.id).first()
    if not ws:
        raise HTTPException(status_code=404, detail="Workspace not found.")
    title = payload.title.strip()[:255] or "Pinned Insight"
    pin = PinnedItem(
        workspace_id=ws.id,
        owner_id=current_user.id,
        title=title,
        item_type=payload.item_type,
        chart_json=json.dumps(payload.chart) if payload.chart is not None else None,
        table_json=json.dumps(payload.table[:50]) if payload.table is not None else None,
        value_text=payload.value_text[:120] if payload.value_text else None,
        sub_text=payload.sub_text[:255] if payload.sub_text else None,
        source_chat_id=payload.source_chat_id,
    )
    db.add(pin)
    db.commit()
    db.refresh(pin)
    record_audit(db, action="dashboard.pin", target_type="pin", target_id=pin.id, owner_id=current_user.id, detail={"title": title})
    return _serialize_pin(pin)


@router.delete("/pins/{pin_id}")
def delete_pinned_item(
    pin_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    pin = db.query(PinnedItem).filter(PinnedItem.id == pin_id, PinnedItem.owner_id == current_user.id).first()
    if not pin:
        raise HTTPException(status_code=404, detail="Pinned item not found.")
    db.delete(pin)
    db.commit()
    record_audit(db, action="dashboard.unpin", target_type="pin", target_id=pin_id, owner_id=current_user.id)
    return {"ok": True}
