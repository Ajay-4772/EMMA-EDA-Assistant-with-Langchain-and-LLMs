"""Big-Data & Warehouse Connector Layer (Free Adapter Pattern).

Implements a unified read-only SQL pushdown interface so EMMA can scale from
local DuckDB files to PostgreSQL, ClickHouse, BigQuery, or Snowflake without
pulling billions of rows into memory or requiring paid services during dev.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from sqlalchemy import create_engine, inspect, text

from app.engines.duckdb_engine import validate_readonly_sql


@dataclass(frozen=True)
class ConnectorInfo:
    id: str
    name: str
    category: str  # warehouse | database | lakehouse | streaming
    cost_tier: str
    status: str  # ready | adapter_stub
    description: str
    required_fields: list[str]


AVAILABLE_CONNECTORS: list[ConnectorInfo] = [
    ConnectorInfo(
        id="duckdb",
        name="Local Files (DuckDB)",
        category="lakehouse",
        cost_tier="Free ($0)",
        status="ready",
        description="CSV, TSV, Parquet, JSON/JSONL, and Excel analyzed out-of-core on disk.",
        required_fields=[],
    ),
    ConnectorInfo(
        id="webhook_stream",
        name="Live Event Stream (Webhook + SSE)",
        category="streaming",
        cost_tier="Free ($0)",
        status="ready",
        description="Real-time JSON event ingestion into DuckDB rolling windows with live anomaly alerts.",
        required_fields=["stream_name"],
    ),
    ConnectorInfo(
        id="postgres",
        name="PostgreSQL",
        category="database",
        cost_tier="Free / Self-hosted",
        status="ready",
        description="Read-only SQL pushdown with LIMIT, statement timeout, and SELECT/WITH guard.",
        required_fields=["connection_url"],
    ),
    ConnectorInfo(
        id="clickhouse",
        name="ClickHouse",
        category="warehouse",
        cost_tier="Free / Open-source",
        status="adapter_stub",
        description="Sub-second analytical pushdown for high-volume event & log tables.",
        required_fields=["host", "port", "database", "username", "password"],
    ),
    ConnectorInfo(
        id="bigquery",
        name="Google BigQuery",
        category="warehouse",
        cost_tier="Free sandbox tier",
        status="adapter_stub",
        description="Cost-capped SQL pushdown (maximum_bytes_billed) for petabyte datasets.",
        required_fields=["project_id", "dataset", "credentials_json"],
    ),
    ConnectorInfo(
        id="snowflake",
        name="Snowflake",
        category="warehouse",
        cost_tier="Paid (Bring your own)",
        status="adapter_stub",
        description="Read-only warehouse SQL pushdown via key-pair auth.",
        required_fields=["account", "warehouse", "database", "schema", "username"],
    ),
    ConnectorInfo(
        id="kafka",
        name="Kafka / Redpanda",
        category="streaming",
        cost_tier="Free / Open-source",
        status="adapter_stub",
        description="Subscribe to high-throughput topics and materialize rolling windows.",
        required_fields=["bootstrap_servers", "topic", "consumer_group"],
    ),
]


class DataConnector(ABC):
    """Unified interface for read-only external data sources."""

    @abstractmethod
    def test_connection(self) -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def list_tables(self) -> list[str]:
        raise NotImplementedError

    @abstractmethod
    def execute_readonly(self, sql: str, max_rows: int = 200) -> dict[str, Any]:
        raise NotImplementedError


class PostgresReadOnlyConnector(DataConnector):
    """Read-only SQL pushdown connector for PostgreSQL (and local/Supabase/Neon free tiers)."""

    def __init__(self, connection_url: str, timeout_ms: int = 10_000) -> None:
        cleaned = connection_url.strip()
        if not (cleaned.startswith("postgresql://") or cleaned.startswith("postgresql+") or cleaned.startswith("postgres://")):
            raise ValueError("Only PostgreSQL connection URLs (postgresql://...) are supported.")
        if cleaned.startswith("postgres://"):
            cleaned = "postgresql://" + cleaned[len("postgres://") :]
        self._url = cleaned
        self._timeout_ms = max(1000, min(timeout_ms, 30_000))

    def __repr__(self) -> str:
        return f"PostgresReadOnlyConnector(url='[REDACTED]', timeout_ms={self._timeout_ms})"

    def _make_engine(self):
        try:
            return create_engine(
                self._url,
                pool_pre_ping=True,
                connect_args={
                    "connect_timeout": 8,
                    "options": f"-c default_transaction_read_only=on -c statement_timeout={self._timeout_ms}",
                },
                future=True,
            )
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "PostgreSQL driver is not installed. Run `pip install psycopg2-binary` in backend/.venv."
            ) from exc

    def test_connection(self) -> dict[str, Any]:
        engine = self._make_engine()
        try:
            with engine.connect() as conn:
                conn.execute(text("SET TRANSACTION READ ONLY"))
                version = conn.execute(text("SELECT version()")).scalar()
                tables = [
                    t for t in inspect(conn).get_table_names(schema="public")
                    if not t.startswith("pg_")
                ]
                return {
                    "ok": True,
                    "version": str(version)[:120] if version else "PostgreSQL",
                    "table_count": len(tables),
                    "tables": tables[:50],
                }
        finally:
            engine.dispose()

    def list_tables(self) -> list[str]:
        engine = self._make_engine()
        try:
            with engine.connect() as conn:
                return [
                    t for t in inspect(conn).get_table_names(schema="public")
                    if not t.startswith("pg_")
                ]
        finally:
            engine.dispose()

    def execute_readonly(self, sql: str, max_rows: int = 200) -> dict[str, Any]:
        safe_sql = validate_readonly_sql(sql, dialect="postgres")
        limit = max(1, min(int(max_rows), 500))
        engine = self._make_engine()
        try:
            with engine.connect() as conn:
                conn.execute(text("SET TRANSACTION READ ONLY"))
                conn.execute(text(f"SET LOCAL statement_timeout = {self._timeout_ms}"))
                wrapped = f"SELECT * FROM ({safe_sql}) AS _emma_pg LIMIT {limit + 1}"
                result = conn.execute(text(wrapped))
                columns = list(result.keys())
                raw_rows = result.fetchall()
                truncated = len(raw_rows) > limit
                rows = [
                    {col: (val if val is None or isinstance(val, (int, float, bool, str)) else str(val)) for col, val in zip(columns, r)}
                    for r in raw_rows[:limit]
                ]
                return {
                    "sql": safe_sql,
                    "columns": columns,
                    "rows": rows,
                    "row_count": len(rows),
                    "truncated": truncated,
                }
        finally:
            engine.dispose()


def list_connectors_catalog() -> list[dict[str, Any]]:
    return [
        {
            "id": c.id,
            "name": c.name,
            "category": c.category,
            "cost_tier": c.cost_tier,
            "status": c.status,
            "description": c.description,
            "required_fields": c.required_fields,
        }
        for c in AVAILABLE_CONNECTORS
    ]
