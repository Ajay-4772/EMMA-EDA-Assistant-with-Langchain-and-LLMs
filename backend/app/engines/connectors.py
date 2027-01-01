"""Big-Data & Warehouse Connector Layer (Free Adapter Pattern).

Implements a unified read-only SQL pushdown interface so EMMA can scale from
local DuckDB files to PostgreSQL, ClickHouse, BigQuery, or Snowflake without
pulling billions of rows into memory or requiring paid services during dev.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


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
        status="adapter_stub",
        description="Read-only SQL pushdown with LIMIT & timeout guards. Install psycopg2-binary to activate.",
        required_fields=["host", "port", "database", "username", "password"],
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
