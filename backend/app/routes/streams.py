import asyncio
import hashlib
import json
import secrets
from typing import Any

from fastapi import APIRouter, Depends, Header, HTTPException, Request, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.core.audit import record_audit
from app.core.security import get_current_user
from app.core.telemetry import SlidingWindowRateLimiter
from app.db.connection import get_db
from app.db.models import StreamSource, User, Workspace, utcnow
from app.engines.streaming import get_stream_window_stats, ingest_event, stream_hub

router = APIRouter(tags=["streams"])

MAX_STREAM_PAYLOAD_BYTES = 64 * 1024  # 64 KB per event
_stream_rate_limiter = SlidingWindowRateLimiter(max_requests=120, window_seconds=60)


class CreateStreamRequest(BaseModel):
    workspace_id: str
    name: str
    connector_type: str = "webhook"


def _hash_stream_token(raw_token: str) -> str:
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def _is_hashed_token(stored: str) -> bool:
    return len(stored) == 64 and all(ch in "0123456789abcdef" for ch in stored)


def _verify_stream_token(stored: str, candidate: str | None) -> bool:
    if not candidate:
        return False
    if _is_hashed_token(stored):
        return secrets.compare_digest(stored, _hash_stream_token(candidate))
    # Legacy plaintext row compatibility
    return secrets.compare_digest(stored, candidate)


def serialize_stream(s: StreamSource, *, raw_token: str | None = None) -> dict:
    return {
        "id": s.id,
        "workspace_id": s.workspace_id,
        "name": s.name,
        "connector_type": s.connector_type,
        # Return raw token only once at creation time; never expose stored hashes or legacy tokens on list.
        "ingest_token": raw_token if raw_token is not None else "",
        "token_configured": bool(s.ingest_token),
        "event_count": s.event_count,
        "last_event_at": s.last_event_at.isoformat() if s.last_event_at else None,
        "created_at": s.created_at.isoformat(),
    }


@router.get("/workspaces/{workspace_id}/streams")
def list_streams(
    workspace_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    ws = db.query(Workspace).filter(Workspace.id == workspace_id, Workspace.owner_id == current_user.id).first()
    if not ws:
        raise HTTPException(status_code=404, detail="Workspace not found.")
    rows = (
        db.query(StreamSource)
        .filter(StreamSource.workspace_id == workspace_id, StreamSource.owner_id == current_user.id)
        .order_by(StreamSource.created_at.desc())
        .all()
    )
    return {"streams": [serialize_stream(s) for s in rows]}


@router.post("/streams", status_code=status.HTTP_201_CREATED)
def create_stream(
    payload: CreateStreamRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    ws = db.query(Workspace).filter(Workspace.id == payload.workspace_id, Workspace.owner_id == current_user.id).first()
    if not ws:
        raise HTTPException(status_code=404, detail="Workspace not found.")
    raw_token = secrets.token_urlsafe(24)
    s = StreamSource(
        workspace_id=ws.id,
        owner_id=current_user.id,
        name=payload.name.strip() or "Live Stream",
        connector_type=payload.connector_type,
        ingest_token=_hash_stream_token(raw_token),
    )
    db.add(s)
    db.commit()
    db.refresh(s)
    record_audit(
        db,
        action="stream.create",
        target_type="stream",
        target_id=s.id,
        owner_id=current_user.id,
        detail={"name": s.name},
    )
    return serialize_stream(s, raw_token=raw_token)


@router.post("/streams/{stream_id}/ingest")
async def webhook_ingest(
    stream_id: str,
    payload: dict[str, Any],
    x_stream_token: str | None = Header(default=None),
    db: Session = Depends(get_db),
) -> dict:
    """Public webhook endpoint authenticated by per-stream secret token."""
    stream = db.get(StreamSource, stream_id)
    if not stream or not _verify_stream_token(stream.ingest_token, x_stream_token):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid stream token.")
    if not _stream_rate_limiter.allow(stream.id):
        raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail="Stream ingest rate limit exceeded.")
    if len(json.dumps(payload, default=str).encode("utf-8")) > MAX_STREAM_PAYLOAD_BYTES:
        raise HTTPException(status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, detail="Event payload exceeds 64 KB limit.")

    event = ingest_event(stream.id, payload)
    stream.event_count += 1
    stream.last_event_at = utcnow()
    db.commit()
    await stream_hub.publish(stream.id, event)
    return {"ok": True, "event": event}


@router.get("/streams/{stream_id}/stats")
def stream_stats(
    stream_id: str,
    window_minutes: int = 60,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    stream = db.query(StreamSource).filter(StreamSource.id == stream_id, StreamSource.owner_id == current_user.id).first()
    if not stream:
        raise HTTPException(status_code=404, detail="Stream not found.")
    return get_stream_window_stats(stream.id, window_minutes=window_minutes)


@router.get("/streams/{stream_id}/events")
async def stream_sse(
    stream_id: str,
    request: Request,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> StreamingResponse:
    stream = db.query(StreamSource).filter(StreamSource.id == stream_id, StreamSource.owner_id == current_user.id).first()
    if not stream:
        raise HTTPException(status_code=404, detail="Stream not found.")

    queue = stream_hub.subscribe(stream.id)

    async def event_generator():
        seq = 0
        try:
            yield f"id: {seq}\ndata: {json.dumps({'type': 'connected', 'stream_id': stream.id})}\n\n"
            while True:
                if await request.is_disconnected():
                    break
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=15.0)
                    seq += 1
                    yield f"id: {seq}\ndata: {json.dumps(event)}\n\n"
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
        finally:
            stream_hub.unsubscribe(stream.id, queue)

    return StreamingResponse(event_generator(), media_type="text/event-stream")
