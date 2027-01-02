import html
import json

from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, Response
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.core.audit import record_audit
from app.core.security import create_share_token, decode_share_token, get_current_user
from app.db.connection import get_db
from app.db.models import Chat, Dataset, Message, User, Workspace, utcnow
from app.engines.duckdb_engine import QuerySafetyError
from app.llm.router import LLMRouterError, provider_status
from app.services.analyst import run_analysis

router = APIRouter(tags=["chat"])


class CreateChatRequest(BaseModel):
    workspace_id: str
    dataset_id: str | None = None
    title: str = "New analysis"


class RenameChatRequest(BaseModel):
    title: str


class SendMessageRequest(BaseModel):
    message: str
    mode: str = "analyst"  # analyst | executive
    dataset_id: str | None = None
    secondary_dataset_id: str | None = None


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
    secondary_dataset: Dataset | None = None
    if active_dataset_id:
        dataset = db.query(Dataset).filter(Dataset.id == active_dataset_id, Dataset.owner_id == current_user.id).first()
        if not dataset:
            raise HTTPException(status_code=404, detail="Dataset not found.")
        chat.dataset_id = dataset.id
    if payload.secondary_dataset_id:
        secondary_dataset = (
            db.query(Dataset)
            .filter(Dataset.id == payload.secondary_dataset_id, Dataset.owner_id == current_user.id)
            .first()
        )
        if not secondary_dataset:
            raise HTTPException(status_code=404, detail="Secondary dataset not found.")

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
        output = run_analysis(
            question=question,
            mode=payload.mode,
            workspace=ws,
            dataset=dataset,
            secondary_dataset=secondary_dataset,
        )
    except LLMRouterError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except QuerySafetyError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Analysis could not be completed. Please rephrase or check dataset columns.") from exc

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
    fmt: str = Query(default="md", pattern="^(md|json|html)$"),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> Response:
    """Export a chat thread as Markdown (.md), JSON (.json), or printable HTML report (.html)."""
    chat = db.query(Chat).filter(Chat.id == chat_id, Chat.owner_id == current_user.id).first()
    if not chat:
        raise HTTPException(status_code=404, detail="Chat not found.")
    ws = db.query(Workspace).filter(Workspace.id == chat.workspace_id, Workspace.owner_id == current_user.id).first()
    dataset = (
        db.query(Dataset)
        .filter(Dataset.id == chat.dataset_id, Dataset.owner_id == current_user.id)
        .first()
        if chat.dataset_id
        else None
    )
    msgs = (
        db.query(Message)
        .filter(Message.chat_id == chat.id, Message.owner_id == current_user.id)
        .order_by(Message.created_at.asc())
        .all()
    )

    safe_name = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in chat.title)[:48] or "memo"
    record_audit(db, action="chat.export", target_type="chat", target_id=chat.id, owner_id=current_user.id, detail={"format": fmt})

    if fmt == "json":
        payload = {
            "title": chat.title,
            "workspace": {"name": ws.name if ws else "", "industry": ws.industry if ws else "", "goals": ws.goals if ws else ""},
            "dataset": (
                {
                    "name": dataset.name,
                    "row_count": dataset.row_count,
                    "column_count": dataset.column_count,
                    "health_score": dataset.health_score,
                }
                if dataset
                else None
            ),
            "generated_at": utcnow().isoformat(),
            "messages": [serialize_message(m) for m in msgs],
        }
        return JSONResponse(
            content=payload,
            headers={"Content-Disposition": f'attachment; filename="emma_{safe_name}.json"'},
        )

    if fmt == "html":
        sections: list[str] = []
        chart_items: list[dict] = []
        for msg in msgs:
            role_label = f"Question ({html.escape(msg.mode)})" if msg.role == "user" else "EMMA Analysis"
            content_html = html.escape(msg.content).replace("\n", "<br>")
            block = f"<section class='msg {msg.role}'><div class='label'>{role_label}</div><p>{content_html}</p>"
            chart = json.loads(msg.chart_json) if msg.chart_json else None
            if chart and isinstance(chart, dict) and chart.get("data"):
                cid = f"emma-chart-{len(chart_items)}"
                chart_items.append({"id": cid, "spec": chart})
                ctitle = html.escape(str(chart.get("title", "Visualization")))
                block += f"<div class='chart-card'><div class='chart-title'>{ctitle}</div><div id='{cid}' class='chart-canvas'></div></div>"
            proof = json.loads(msg.proof_json) if msg.proof_json else None
            if proof and proof.get("sql"):
                block += f"<pre><code>{html.escape(proof['sql'])}</code></pre>"
            table = json.loads(msg.table_json) if msg.table_json else None
            if table and isinstance(table, list) and table and isinstance(table[0], dict):
                cols = list(table[0].keys())
                thead = "".join(f"<th>{html.escape(str(c))}</th>" for c in cols)
                tbody = "".join(
                    "<tr>" + "".join(f"<td>{html.escape(str(r.get(c, '')))}</td>" for c in cols) + "</tr>"
                    for r in table[:25]
                )
                block += f"<div class='table-wrap'><table><thead><tr>{thead}</tr></thead><tbody>{tbody}</tbody></table></div>"
            block += "</section>"
            sections.append(block)

        charts_json = json.dumps(chart_items, default=str).replace("</", "<\\/")
        doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>EMMA Report — {html.escape(chat.title)}</title>
<script src="https://cdn.jsdelivr.net/npm/echarts@5/dist/echarts.min.js"></script>
<style>
  * {{ box-sizing: border-box; }}
  body {{ font-family: Inter, system-ui, -apple-system, sans-serif; max-width: 960px; margin: 36px auto; padding: 0 24px 48px; color: #0a0a0a; line-height: 1.6; background: #fff; }}
  header {{ display: flex; justify-content: space-between; align-items: flex-end; gap: 12px; border-bottom: 1px solid #e5e5e5; padding-bottom: 16px; margin-bottom: 24px; flex-wrap: wrap; }}
  h1 {{ font-size: 24px; margin: 0 0 4px; letter-spacing: -0.02em; }}
  .meta {{ color: #666; font-size: 13px; }}
  .btn {{ border: 1px solid #d4d4d4; background: #fff; color: #000; padding: 7px 14px; border-radius: 8px; font-size: 12px; font-weight: 500; cursor: pointer; }}
  .btn:hover {{ background: #f5f5f5; }}
  .msg {{ margin: 20px 0; padding: 18px; border: 1px solid #e5e5e5; border-radius: 12px; break-inside: avoid; }}
  .msg.user {{ background: #fafafa; }}
  .label {{ font-size: 11px; font-weight: 600; text-transform: uppercase; letter-spacing: .05em; color: #666; margin-bottom: 6px; }}
  .chart-card {{ border: 1px solid #e5e5e5; border-radius: 10px; padding: 14px; margin: 14px 0; background: #fff; }}
  .chart-title {{ font-size: 13px; font-weight: 600; margin-bottom: 6px; text-align: center; }}
  .chart-canvas {{ width: 100%; height: 340px; }}
  pre {{ background: #111; color: #fff; padding: 12px 14px; border-radius: 8px; font-size: 12px; white-space: pre-wrap; word-break: break-word; }}
  .table-wrap {{ overflow-x: auto; margin-top: 12px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12px; }}
  th, td {{ border: 1px solid #e5e5e5; padding: 6px 8px; text-align: left; }}
  th {{ background: #f5f5f5; font-weight: 600; }}
  @media print {{ .no-print {{ display: none; }} body {{ margin: 12px; }} .chart-canvas {{ height: 280px; }} }}
</style>
</head>
<body>
  <header>
    <div>
      <h1>{html.escape(chat.title)}</h1>
      <div class="meta">Workspace: {html.escape(ws.name if ws else 'Unknown')} · Generated: {utcnow().strftime('%Y-%m-%d %H:%M UTC')}</div>
    </div>
    <button class="btn no-print" onclick="window.print()">Print / Save PDF</button>
  </header>
  {''.join(sections)}
  <script>
    const items = {charts_json};
    const palette = ['#2563EB', '#D4A373', '#E11D48', '#7C3AED', '#059669', '#0891B2', '#D97706', '#4F46E5', '#0D9488', '#C026D3'];
    function pickColor(seed) {{ let h = 0; for (let i = 0; i < seed.length; i++) h = (h * 31 + seed.charCodeAt(i)) >>> 0; return palette[h % palette.length]; }}
    items.forEach(({{ id, spec }}) => {{
      const el = document.getElementById(id);
      if (!el || typeof echarts === 'undefined') return;
      const chart = echarts.init(el);
      const rows = spec.data || [];
      const cats = rows.map(r => {{ const s = String(r[spec.x] ?? ''); return s.length > 20 ? s.slice(0, 18) + '…' : s; }});
      const vals = rows.map(r => Number(r[spec.y]) || 0);
      const cColor = pickColor(`${{spec.title}}|${{spec.x}}|${{spec.y}}|${{spec.type}}`);
      let opt = {{ color: palette, tooltip: {{ trigger: spec.type === 'pie' || spec.type === 'donut' || spec.type === 'funnel' ? 'item' : 'axis' }} }};
      if (spec.type === 'pie' || spec.type === 'donut') {{
        opt.legend = {{ bottom: 0, type: 'scroll' }};
        opt.series = [{{ type: 'pie', radius: spec.type === 'donut' ? ['42%', '68%'] : '65%', center: ['50%', '46%'], data: rows.map((r, i) => ({{ name: cats[i], value: vals[i], itemStyle: {{ color: palette[i % palette.length] }} }})) }}];
      }} else if (spec.type === 'scatter' || spec.type === 'bubble') {{
        opt.xAxis = {{ type: 'value', name: spec.x }};
        opt.yAxis = {{ type: 'value', name: spec.y }};
        opt.series = [{{ type: 'scatter', symbolSize: 10, itemStyle: {{ color: cColor, opacity: 0.78 }}, data: rows.map(r => [Number(r[spec.x]) || 0, Number(r[spec.y]) || 0]) }}];
      }} else if (spec.type === 'funnel') {{
        opt.series = [{{ type: 'funnel', left: '10%', width: '80%', sort: 'descending', data: rows.map((r, i) => ({{ name: cats[i], value: vals[i], itemStyle: {{ color: palette[i % palette.length] }} }})) }}];
      }} else if (spec.type === 'treemap') {{
        opt.series = [{{ type: 'treemap', breadcrumb: {{ show: false }}, data: rows.map((r, i) => ({{ name: cats[i], value: vals[i], itemStyle: {{ color: palette[i % palette.length] }} }})) }}];
      }} else if (spec.type === 'line' || spec.type === 'area') {{
        opt.grid = {{ left: 52, right: 20, top: 20, bottom: 52, containLabel: true }};
        opt.xAxis = {{ type: 'category', data: cats, axisLabel: {{ rotate: cats.length > 6 ? 24 : 0 }} }};
        opt.yAxis = {{ type: 'value' }};
        opt.series = [{{ type: 'line', smooth: true, data: vals, lineStyle: {{ color: cColor, width: 2.5 }}, itemStyle: {{ color: cColor }}, areaStyle: spec.type === 'area' ? {{ opacity: 0.18 }} : undefined }}];
      }} else {{
        opt.grid = {{ left: 52, right: 20, top: 20, bottom: 58, containLabel: true }};
        opt.xAxis = {{ type: 'category', data: cats, axisLabel: {{ rotate: cats.length > 6 ? 24 : 0 }} }};
        opt.yAxis = {{ type: 'value' }};
        opt.series = [{{ type: 'bar', barMaxWidth: 42, data: vals, itemStyle: {{ color: cColor, borderRadius: [4, 4, 0, 0] }} }}];
      }}
      chart.setOption(opt);
      window.addEventListener('resize', () => chart.resize());
    }});
  </script>
</body>
</html>"""
        return HTMLResponse(
            content=doc,
            headers={"Content-Disposition": f'attachment; filename="emma_{safe_name}.html"'},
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
            chart = json.loads(msg.chart_json) if msg.chart_json else None
            if chart and isinstance(chart, dict) and chart.get("data"):
                lines.append(
                    f"**Visualization:** {chart.get('title', 'Chart')} (`{chart.get('type', 'bar')}` · "
                    f"x=`{chart.get('x', '')}`, y=`{chart.get('y', '')}`)"
                )
                lines.append("")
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

    return PlainTextResponse(
        content="\n".join(lines),
        media_type="text/markdown; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="emma_{safe_name}.md"'},
    )


@router.patch("/chats/{chat_id}")
def rename_chat(
    chat_id: str,
    payload: RenameChatRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    title = payload.title.strip()[:120]
    if not title:
        raise HTTPException(status_code=400, detail="Chat title cannot be empty.")
    chat = db.query(Chat).filter(Chat.id == chat_id, Chat.owner_id == current_user.id).first()
    if not chat:
        raise HTTPException(status_code=404, detail="Chat not found.")
    chat.title = title
    chat.updated_at = utcnow()
    db.commit()
    db.refresh(chat)
    return serialize_chat(chat)


@router.post("/chats/{chat_id}/share")
def create_chat_share_link(
    chat_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    chat = db.query(Chat).filter(Chat.id == chat_id, Chat.owner_id == current_user.id).first()
    if not chat:
        raise HTTPException(status_code=404, detail="Chat not found.")
    ttl_seconds = 604800  # 7 days
    token = create_share_token(chat.id, current_user.id, ttl_seconds=ttl_seconds)
    record_audit(db, action="chat.share", target_type="chat", target_id=chat.id, owner_id=current_user.id)
    return {"token": token, "expires_in_seconds": ttl_seconds}


@router.get("/shared/{token}")
def get_shared_report(token: str, db: Session = Depends(get_db)) -> dict:
    """Public read-only report view. Strips internal proof SQL, hashes, and tenant IDs."""
    payload = decode_share_token(token)
    chat_id = str(payload["chat_id"])
    owner_id = str(payload["owner_id"])
    chat = db.query(Chat).filter(Chat.id == chat_id, Chat.owner_id == owner_id).first()
    if not chat:
        raise HTTPException(status_code=404, detail="Shared report not found or deleted.")
    msgs = (
        db.query(Message)
        .filter(Message.chat_id == chat.id, Message.owner_id == owner_id)
        .order_by(Message.created_at.asc())
        .all()
    )
    return {
        "title": chat.title,
        "created_at": chat.created_at.isoformat(),
        "updated_at": chat.updated_at.isoformat(),
        "messages": [
            {
                "id": m.id,
                "role": m.role,
                "content": m.content,
                "chart": json.loads(m.chart_json) if m.chart_json else None,
                "table": json.loads(m.table_json) if m.table_json else None,
                "created_at": m.created_at.isoformat(),
            }
            for m in msgs
        ],
    }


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
