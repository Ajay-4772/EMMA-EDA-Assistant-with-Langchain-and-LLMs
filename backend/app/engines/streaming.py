"""Free Real-Time Streaming Engine (Webhook -> DuckDB Rolling Windows + SSE).

Gives EMMA live streaming ingestion, window aggregations (5m / 1h / 24h),
and z-score anomaly detection without requiring a paid Kafka cluster.
"""

import asyncio
import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import duckdb

from app.config import settings


def _stream_db_path(stream_id: str) -> Path:
    stream_dir = settings.data_dir / "streams"
    stream_dir.mkdir(parents=True, exist_ok=True)
    # Strict filename safety: keep only alphanumeric and hyphens
    safe_id = "".join(ch for ch in stream_id if ch.isalnum() or ch == "-")
    return stream_dir / f"{safe_id}.duckdb"


class StreamHub:
    """In-process pub/sub hub for pushing live events to SSE subscribers."""

    def __init__(self) -> None:
        self._queues: dict[str, set[asyncio.Queue[dict[str, Any]]]] = {}

    def subscribe(self, stream_id: str) -> asyncio.Queue[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=100)
        self._queues.setdefault(stream_id, set()).add(q)
        return q

    def unsubscribe(self, stream_id: str, q: asyncio.Queue[dict[str, Any]]) -> None:
        subs = self._queues.get(stream_id)
        if subs:
            subs.discard(q)
            if not subs:
                self._queues.pop(stream_id, None)

    async def publish(self, stream_id: str, event: dict[str, Any]) -> None:
        for q in list(self._queues.get(stream_id, set())):
            try:
                q.put_nowait(event)
            except asyncio.QueueFull:
                pass


stream_hub = StreamHub()


def _init_stream_db(conn: duckdb.DuckDBPyConnection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS events (
            event_ts TIMESTAMPTZ NOT NULL,
            metric_name VARCHAR,
            metric_value DOUBLE,
            payload_json VARCHAR NOT NULL
        )
        """
    )


def ingest_event(stream_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Persist an incoming JSON event into the stream's DuckDB rolling store."""
    now = datetime.now(timezone.utc)
    metric_name = str(payload.get("metric") or payload.get("event") or "event")
    raw_value = payload.get("value")
    metric_value: float | None = None
    if isinstance(raw_value, (int, float)) and not isinstance(raw_value, bool):
        if not (math.isnan(raw_value) or math.isinf(raw_value)):
            metric_value = float(raw_value)

    conn = duckdb.connect(str(_stream_db_path(stream_id)))
    try:
        conn.execute("SET TimeZone = 'UTC'")
        _init_stream_db(conn)
        conn.execute(
            "INSERT INTO events VALUES (?, ?, ?, ?)",
            [now.replace(tzinfo=None), metric_name, metric_value, json.dumps(payload, default=str)],
        )
    finally:
        conn.close()

    return {
        "event_ts": now.isoformat(),
        "metric": metric_name,
        "value": metric_value,
        "payload": payload,
    }


def get_stream_window_stats(
    stream_id: str,
    window_minutes: int = 60,
    z_threshold: float = 2.5,
    min_samples: int = 5,
) -> dict[str, Any]:
    """Compute rolling window aggregates and conservative z-score anomaly flags."""
    db_path = _stream_db_path(stream_id)
    if not db_path.exists():
        return {
            "window_minutes": window_minutes,
            "event_count": 0,
            "avg_value": None,
            "min_value": None,
            "max_value": None,
            "recent_events": [],
            "anomalies": [],
            "anomaly_config": {"z_threshold": z_threshold, "min_samples": min_samples},
        }

    cutoff = (datetime.now(timezone.utc) - timedelta(minutes=max(1, window_minutes))).replace(tzinfo=None)
    conn = duckdb.connect(str(db_path), read_only=True)
    try:
        conn.execute("SET TimeZone = 'UTC'")
        summary = conn.execute(
            """
            SELECT COUNT(*), COUNT(metric_value), AVG(metric_value), MIN(metric_value), MAX(metric_value), STDDEV(metric_value)
            FROM events
            WHERE event_ts >= ?
            """,
            [cutoff],
        ).fetchone()
        count = int(summary[0])
        numeric_count = int(summary[1])
        avg_val = summary[2]
        min_val = summary[3]
        max_val = summary[4]
        std_val = summary[5]

        recent_raw = conn.execute(
            """
            SELECT strftime(event_ts, '%Y-%m-%dT%H:%M:%SZ'), metric_name, metric_value, payload_json
            FROM events
            ORDER BY event_ts DESC
            LIMIT 25
            """
        ).fetchall()
        recent = [
            {
                "event_ts": str(r[0]),
                "metric": r[1],
                "value": round(r[2], 4) if r[2] is not None else None,
                "payload": json.loads(r[3]),
            }
            for r in recent_raw
        ]

        anomalies: list[dict[str, Any]] = []
        # Avoid false alerts when history is too sparse or variance is zero.
        if numeric_count >= min_samples and avg_val is not None and std_val is not None and std_val > 0:
            for item in recent:
                val = item["value"]
                if val is not None:
                    z = (val - avg_val) / std_val
                    if abs(z) >= z_threshold:
                        anomalies.append({
                            "event_ts": item["event_ts"],
                            "metric": item["metric"],
                            "value": val,
                            "z_score": round(z, 2),
                            "baseline_mean": round(avg_val, 4),
                            "baseline_stddev": round(std_val, 4),
                            "sample_count": numeric_count,
                        })

        return {
            "window_minutes": window_minutes,
            "event_count": count,
            "avg_value": round(avg_val, 4) if avg_val is not None else None,
            "min_value": round(min_val, 4) if min_val is not None else None,
            "max_value": round(max_val, 4) if max_val is not None else None,
            "recent_events": recent,
            "anomalies": anomalies,
            "anomaly_config": {"z_threshold": z_threshold, "min_samples": min_samples},
        }
    finally:
        conn.close()
