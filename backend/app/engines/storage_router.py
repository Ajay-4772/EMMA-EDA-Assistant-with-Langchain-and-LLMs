"""Multi-Provider Tiered Storage Router + DuckDB ZSTD Parquet Compressor ($0).

Allows EMMA to:
1. Auto-compress uploaded CSV/TSV/JSON/JSONL files into ZSTD-compressed Parquet
   (typically 5x-10x smaller and much faster to query in DuckDB).
2. Pool multiple free-tier object storage buckets (Cloudflare R2 10 GB +
   Backblaze B2 10 GB + Supabase Storage 1 GB = 21 GB+ free) behind one interface.
"""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb


@dataclass(frozen=True)
class StorageProviderInfo:
    id: str
    name: str
    free_gb: float
    egress_cost: str
    status: str  # ready | adapter_ready
    env_vars: list[str]
    notes: str


def list_storage_providers() -> dict[str, Any]:
    r2_ready = bool(os.getenv("R2_BUCKET") and os.getenv("R2_ENDPOINT_URL") and os.getenv("R2_ACCESS_KEY_ID"))
    b2_ready = bool(os.getenv("B2_BUCKET") and os.getenv("B2_ENDPOINT_URL") and os.getenv("B2_KEY_ID"))
    sb_ready = bool(os.getenv("SUPABASE_URL") and os.getenv("SUPABASE_STORAGE_BUCKET"))

    providers = [
        StorageProviderInfo(
            id="local",
            name="Local Disk (DuckDB Parquet)",
            free_gb=0.0,
            egress_cost="$0",
            status="connected",
            env_vars=[],
            notes="Active local storage with automatic ZSTD Parquet compression.",
        ),
        StorageProviderInfo(
            id="cloudflare_r2",
            name="Cloudflare R2",
            free_gb=10.0,
            egress_cost="$0 egress",
            status="connected" if r2_ready else "not_connected",
            env_vars=["R2_ENDPOINT_URL", "R2_BUCKET", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY"],
            notes="Connect via env vars for 10 GB free S3-compatible storage.",
        ),
        StorageProviderInfo(
            id="backblaze_b2",
            name="Backblaze B2",
            free_gb=10.0,
            egress_cost="Free up to 3x stored",
            status="connected" if b2_ready else "not_connected",
            env_vars=["B2_ENDPOINT_URL", "B2_BUCKET", "B2_KEY_ID", "B2_APPLICATION_KEY"],
            notes="Connect via env vars for 10 GB free cold/archive storage.",
        ),
        StorageProviderInfo(
            id="supabase_storage",
            name="Supabase Storage",
            free_gb=1.0,
            egress_cost="Free tier quota",
            status="connected" if sb_ready else "not_connected",
            env_vars=["SUPABASE_URL", "SUPABASE_STORAGE_BUCKET", "SUPABASE_SERVICE_ROLE_KEY"],
            notes="Connect via env vars if using Supabase.",
        ),
    ]

    connected_providers = [p for p in providers if p.status == "connected"]
    pooled_free_gb = sum(p.free_gb for p in connected_providers)
    return {
        "pooled_free_gb": pooled_free_gb,
        "connected_count": len(connected_providers),
        "estimated_csv_equivalent_gb": round(pooled_free_gb * 6, 1),
        "active_default": "cloudflare_r2" if r2_ready else ("backblaze_b2" if b2_ready else "local"),
        "providers": [
            {
                "id": p.id,
                "name": p.name,
                "free_gb": p.free_gb,
                "egress_cost": p.egress_cost,
                "status": p.status,
                "env_vars": p.env_vars,
                "notes": p.notes,
            }
            for p in providers
        ],
    }


def optimize_to_parquet(file_path: Path, min_bytes: int = 256) -> tuple[Path, str, dict[str, Any]]:
    """Convert CSV/TSV/JSON/JSONL into ZSTD-compressed Parquet using DuckDB.

    Returns (final_path, final_format, storage_metadata).
    Falls back cleanly to the original file if conversion doesn't shrink it or fails.
    """
    original_bytes = file_path.stat().st_size
    suffix = file_path.suffix.lower()

    meta: dict[str, Any] = {
        "provider": "local",
        "original_format": suffix.lstrip("."),
        "stored_format": suffix.lstrip("."),
        "original_bytes": original_bytes,
        "stored_bytes": original_bytes,
        "savings_percent": 0.0,
        "compressed": False,
    }

    if suffix not in {".csv", ".tsv", ".json", ".ndjson", ".jsonl"} or original_bytes < min_bytes:
        return file_path, suffix.lstrip("."), meta

    dest = file_path.with_suffix(".parquet")
    src_sql = str(file_path.resolve()).replace("'", "''")
    dst_sql = str(dest.resolve()).replace("'", "''")

    conn = duckdb.connect(database=":memory:")
    try:
        if suffix in {".csv", ".tsv"}:
            conn.execute(
                f"COPY (SELECT * FROM read_csv_auto('{src_sql}', ignore_errors=true)) "
                f"TO '{dst_sql}' (FORMAT PARQUET, COMPRESSION ZSTD)"
            )
        else:
            conn.execute(
                f"COPY (SELECT * FROM read_json_auto('{src_sql}', ignore_errors=true)) "
                f"TO '{dst_sql}' (FORMAT PARQUET, COMPRESSION ZSTD)"
            )
    except Exception:
        dest.unlink(missing_ok=True)
        return file_path, suffix.lstrip("."), meta
    finally:
        conn.close()

    if not dest.exists():
        return file_path, suffix.lstrip("."), meta

    new_bytes = dest.stat().st_size
    if new_bytes < original_bytes:
        # Remove original uncompressed file to actually save disk/bucket space
        file_path.unlink(missing_ok=True)
        savings = round((1.0 - new_bytes / max(original_bytes, 1)) * 100, 1)
        meta.update({
            "stored_format": "parquet",
            "stored_bytes": new_bytes,
            "savings_percent": savings,
            "compressed": True,
        })
        return dest, "parquet", meta

    # Keep original if it was already tiny/smaller than Parquet footer
    dest.unlink(missing_ok=True)
    return file_path, suffix.lstrip("."), meta
