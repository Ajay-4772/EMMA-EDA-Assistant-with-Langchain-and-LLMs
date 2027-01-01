import json

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.core.audit import record_audit
from app.core.security import get_current_user
from app.db.connection import get_db
from app.db.models import Chat, Dataset, Message, User, Workspace, utcnow
from app.llm.router import LLMRouterError, provider_status
from app.services.analyst import run_analysis

router = APIRouter(tags=["chat"])


class CreateChatRequest(BaseModel):
    workspace_id: str
    dataset_id: str | None = None
    title: str = "New analysis"


class SendMessageRequest(BaseModel):
    message: str
    mode: str = "analyst"  # analyst | executive
    dataset_id: str | None = None


def serialize_message(m: Message) -> dict:
    return {
        "id": m.id,
        "role": m.role,
        "mode": m.mode,
        "content": m.content,
        "table": json.loads(m.table_json) if m.table_json else None,
        "chart": json.loads(m.chart_json) if m.chart_json else None,
        "proof": json.loads(m.proof_json) if m.proof_json else None,
        "followups": json.loads(m.followups_json) if m.followups_json else [],
        "created_at": m.created_at.isoformat(),
    }


def serialize_chat(c: Chat) -> dict:
    return {
        "id": c.id,
        "workspace_id": c.workspace_id,
        "dataset_id": c.dataset_id,
        "title": c.title,
        "created_at": c.created_at.isoformat(),
        "updated_at": c.updated_at.isoformat(),
    }


@router.get("/llm/providers")
def get_llm_providers(current_user: User = Depends(get_current_user)) -> dict:
    return {"providers": provider_status()}


@router.get("/workspaces/{workspace_id}/chats")
def list_chats(
    workspace_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    ws = db.query(Workspace).filter(Workspace.id == workspace_id, Workspace.owner_id == current_user.id).first()
    if not ws:
        raise HTTPException(status_code=404, detail="Workspace not found.")
    rows = (
        db.query(Chat)
        .filter(Chat.workspace_id == workspace_id, Chat.owner_id == current_user.id)
        .order_by(Chat.updated_at.desc())
        .all()
    )
    return {"chats": [serialize_chat(c) for c in rows]}


@router.post("/chats", status_code=status.HTTP_201_CREATED)
def create_chat(
    payload: CreateChatRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    ws = db.query(Workspace).filter(Workspace.id == payload.workspace_id, Workspace.owner_id == current_user.id).first()
    if not ws:
        raise HTTPException(status_code=404, detail="Workspace not found.")
    if payload.dataset_id:
        ds = db.query(Dataset).filter(Dataset.id == payload.dataset_id, Dataset.owner_id == current_user.id).first()
        if not ds:
            raise HTTPException(status_code=404, detail="Dataset not found.")
    chat = Chat(
        workspace_id=ws.id,
        owner_id=current_user.id,
        dataset_id=payload.dataset_id,
        title=payload.title.strip() or "New analysis",
    )
    db.add(chat)
    db.commit()
    db.refresh(chat)
    return serialize_chat(chat)


@router.get("/chats/{chat_id}")
def get_chat(
    chat_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    chat = db.query(Chat).filter(Chat.id == chat_id, Chat.owner_id == current_user.id).first()
    if not chat:
        raise HTTPException(status_code=404, detail="Chat not found.")
    msgs = (
        db.query(Message)
        .filter(Message.chat_id == chat.id, Message.owner_id == current_user.id)
        .order_by(Message.created_at.asc())
        .all()
    )
    return {"chat": serialize_chat(chat), "messages": [serialize_message(m) for m in msgs]}


@router.post("/chats/{chat_id}/messages")
def send_message(
    chat_id: str,
    payload: SendMessageRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    question = payload.message.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    chat = db.query(Chat).filter(Chat.id == chat_id, Chat.owner_id == current_user.id).first()
    if not chat:
        raise HTTPException(status_code=404, detail="Chat not found.")
    ws = db.query(Workspace).filter(Workspace.id == chat.workspace_id, Workspace.owner_id == current_user.id).first()
    if not ws:
        raise HTTPException(status_code=404, detail="Workspace not found.")

    active_dataset_id = payload.dataset_id or chat.dataset_id
    dataset: Dataset | None = None
    if active_dataset_id:
        dataset = db.query(Dataset).filter(Dataset.id == active_dataset_id, Dataset.owner_id == current_user.id).first()
        if not dataset:
            raise HTTPException(status_code=404, detail="Dataset not found.")
        chat.dataset_id = dataset.id

    user_msg = Message(
        chat_id=chat.id,
        owner_id=current_user.id,
        role="user",
        mode=payload.mode,
        content=question,
    )
    db.add(user_msg)
    if chat.title == "New analysis":
        chat.title = question[:72]
    chat.updated_at = utcnow()
    db.commit()

    try:
        output = run_analysis(question=question, mode=payload.mode, workspace=ws, dataset=dataset)
    except LLMRouterError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Analysis could not be completed: {exc}") from exc

    assistant_msg = Message(
        chat_id=chat.id,
        owner_id=current_user.id,
        role="assistant",
        mode=output.proof.get("mode", payload.mode),
        content=output.answer,
        table_json=json.dumps(output.table) if output.table is not None else None,
        chart_json=json.dumps(output.chart) if output.chart is not None else None,
        proof_json=json.dumps(output.proof),
        followups_json=json.dumps(output.followups),
    )
    db.add(assistant_msg)
    chat.updated_at = utcnow()
    db.commit()
    db.refresh(assistant_msg)

    record_audit(
        db,
        action="chat.analyze",
        target_type="chat",
        target_id=chat.id,
        owner_id=current_user.id,
        detail={"dataset_id": active_dataset_id, "provider": output.proof.get("provider")},
    )
    return {"user_message": serialize_message(user_msg), "assistant_message": serialize_message(assistant_msg)}


@router.get("/chats/{chat_id}/export")
def export_decision_memo(
    chat_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> PlainTextResponse:
    """Export a chat thread as a reproducible Markdown Decision Memo with SQL proof & caveats."""
    chat = db.query(Chat).filter(Chat.id == chat_id, Chat.owner_id == current_user.id).first()
    if not chat:
        raise HTTPException(status_code=404, detail="Chat not found.")
    ws = db.query(Workspace).filter(Workspace.id == chat.workspace_id, Workspace.owner_id == current_user.id).first()
    dataset = db.get(Dataset, chat.dataset_id) if chat.dataset_id else None
    msgs = (
        db.query(Message)
        .filter(Message.chat_id == chat.id, Message.owner_id == current_user.id)
        .order_by(Message.created_at.asc())
        .all()
    )

    lines: list[str] = [
        f"# Decision Memo: {chat.title}",
        "",
        f"- **Workspace:** {ws.name if ws else 'Unknown'}" + (f" ({ws.industry})" if ws and ws.industry else ""),
        f"- **Generated:** {utcnow().strftime('%Y-%m-%d %H:%M UTC')}",
    ]
    if ws and ws.goals:
        lines.append(f"- **Goals:** {ws.goals}")
    if dataset:
        lines.append(
            f"- **Dataset:** `{dataset.name}` ({dataset.row_count:,} rows × {dataset.column_count} cols, "
            f"health score **{dataset.health_score}/100**)"
        )
    lines.extend(["", "---", ""])

    for msg in msgs:
        if msg.role == "user":
            lines.extend([f"## Question ({msg.mode.capitalize()} View)", "", msg.content, ""])
        else:
            lines.extend(["### EMMA Analysis", "", msg.content, ""])
            table = json.loads(msg.table_json) if msg.table_json else None
            if table and isinstance(table, list) and len(table) > 0 and isinstance(table[0], dict):
                cols = list(table[0].keys())
                lines.append("| " + " | ".join(str(c) for c in cols) + " |")
                lines.append("| " + " | ".join("---" for _ in cols) + " |")
                for row in table[:15]:
                    lines.append("| " + " | ".join(str(row.get(c, "")) for c in cols) + " |")
                if len(table) > 15:
                    lines.append(f"\n_Showing first 15 of {len(table)} rows._")
                lines.append("")

            proof = json.loads(msg.proof_json) if msg.proof_json else None
            if proof:
                lines.append(
                    f"**Proof:** `{proof.get('provider', 'unknown')} / {proof.get('model', 'unknown')}` "
                    f"· Source: `{proof.get('source', 'n/a')}` · Rows returned: {proof.get('row_count', 0)}"
                )
                if proof.get("sql"):
                    lines.extend(["", "```sql", proof["sql"], "```"])
                warnings = proof.get("warnings") or []
                if warnings:
                    lines.extend(["", "**Data Quality Caveats:**", *[f"- {w}" for w in warnings]])
                assumptions = proof.get("assumptions") or []
                if assumptions:
                    lines.extend(["", "**Assumptions:**", *[f"- {a}" for a in assumptions]])
                lines.append("")
            lines.extend(["---", ""])

    record_audit(db, action="chat.export", target_type="chat", target_id=chat.id, owner_id=current_user.id)
    safe_name = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in chat.title)[:48] or "memo"
    return PlainTextResponse(
        content="\n".join(lines),
        media_type="text/markdown; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="emma_{safe_name}.md"'},
    )


@router.delete("/chats/{chat_id}")
def delete_chat(
    chat_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    chat = db.query(Chat).filter(Chat.id == chat_id, Chat.owner_id == current_user.id).first()
    if not chat:
        raise HTTPException(status_code=404, detail="Chat not found.")
    db.delete(chat)
    db.commit()
    record_audit(db, action="chat.delete", target_type="chat", target_id=chat_id, owner_id=current_user.id)
    return {"ok": True}
