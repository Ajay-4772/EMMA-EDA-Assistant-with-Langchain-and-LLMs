"""Multi-Provider Tiered Storage Router + DuckDB ZSTD Parquet Compressor ($0).

Allows EMMA to:
1. Auto-compress uploaded CSV/TSV/JSON/JSONL files into ZSTD-compressed Parquet
   (typically 5x-10x smaller and much faster to query in DuckDB).
2. Pool multiple free-tier object storage buckets (Cloudflare R2 10 GB +
   Backblaze B2 10 GB + Supabase Storage 1 GB = 21 GB+ free) behind one interface.
"""

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb

logger = logging.getLogger("emma.storage")


def r2_is_configured() -> bool:
    return bool(
        os.getenv("R2_ENDPOINT_URL", "").strip()
        and os.getenv("R2_BUCKET", "").strip()
        and os.getenv("R2_ACCESS_KEY_ID", "").strip()
        and os.getenv("R2_SECRET_ACCESS_KEY", "").strip()
    )


def b2_is_configured() -> bool:
    return bool(
        os.getenv("B2_ENDPOINT_URL", "").strip()
        and os.getenv("B2_BUCKET", "").strip()
        and os.getenv("B2_KEY_ID", "").strip()
        and os.getenv("B2_APPLICATION_KEY", "").strip()
    )


def _get_r2_client():
    import boto3
    from botocore.config import Config

    return boto3.client(
        "s3",
        endpoint_url=os.getenv("R2_ENDPOINT_URL", "").strip(),
        aws_access_key_id=os.getenv("R2_ACCESS_KEY_ID", "").strip(),
        aws_secret_access_key=os.getenv("R2_SECRET_ACCESS_KEY", "").strip(),
        region_name="auto",
        config=Config(retries={"max_attempts": 2, "mode": "standard"}, connect_timeout=8, read_timeout=30),
    )


def _get_b2_client():
    import boto3
    from botocore.config import Config

    return boto3.client(
        "s3",
        endpoint_url=os.getenv("B2_ENDPOINT_URL", "").strip(),
        aws_access_key_id=os.getenv("B2_KEY_ID", "").strip(),
        aws_secret_access_key=os.getenv("B2_APPLICATION_KEY", "").strip(),
        config=Config(retries={"max_attempts": 2, "mode": "standard"}, connect_timeout=8, read_timeout=30),
    )


def upload_file_to_r2(local_path: Path, object_key: str) -> dict[str, Any]:
    """Upload a dataset file to Cloudflare R2 if configured; fail-safe to local disk."""
    if not r2_is_configured() or not local_path.exists():
        return {"remote_synced": False, "provider": "local", "object_key": None}

    bucket = os.getenv("R2_BUCKET", "").strip()
    try:
        client = _get_r2_client()
        client.upload_file(str(local_path), bucket, object_key)
        logger.info("r2_upload_ok key=%s bytes=%s", object_key, local_path.stat().st_size)
        return {"remote_synced": True, "provider": "cloudflare_r2", "object_key": object_key}
    except Exception as exc:
        logger.warning("r2_upload_failed key=%s error=%s", object_key, type(exc).__name__)
        return {"remote_synced": False, "provider": "local", "object_key": None}


def upload_file_to_b2(local_path: Path, object_key: str) -> dict[str, Any]:
    """Upload a dataset file to Backblaze B2 if configured; fail-safe to local disk."""
    if not b2_is_configured() or not local_path.exists():
        return {"remote_synced": False, "provider": "local", "object_key": None}

    bucket = os.getenv("B2_BUCKET", "").strip()
    try:
        client = _get_b2_client()
        client.upload_file(str(local_path), bucket, object_key)
        logger.info("b2_upload_ok key=%s bytes=%s", object_key, local_path.stat().st_size)
        return {"remote_synced": True, "provider": "backblaze_b2", "object_key": object_key}
    except Exception as exc:
        logger.warning("b2_upload_failed key=%s error=%s", object_key, type(exc).__name__)
        return {"remote_synced": False, "provider": "local", "object_key": None}


def upload_file_with_failover(local_path: Path, object_key: str) -> dict[str, Any]:
    """Primary Cloudflare R2 ($0 egress) with automatic Backblaze B2 failover."""
    if r2_is_configured():
        res = upload_file_to_r2(local_path, object_key)
        if res["remote_synced"]:
            return res
    if b2_is_configured():
        res = upload_file_to_b2(local_path, object_key)
        if res["remote_synced"]:
            return res
    return {"remote_synced": False, "provider": "local", "object_key": None}


def ensure_local_copy(
    file_path: Path,
    object_key: str | None = None,
    provider: str | None = None,
) -> Path:
    """Return local dataset path, restoring strictly from the owning remote provider if evicted."""
    if file_path.exists():
        return file_path
    if not object_key:
        return file_path

    file_path.parent.mkdir(parents=True, exist_ok=True)
    target = provider or "cloudflare_r2"
    try:
        if target == "backblaze_b2" and b2_is_configured():
            _get_b2_client().download_file(os.getenv("B2_BUCKET", "").strip(), object_key, str(file_path))
            logger.info("b2_restore_ok key=%s", object_key)
        elif target == "cloudflare_r2" and r2_is_configured():
            _get_r2_client().download_file(os.getenv("R2_BUCKET", "").strip(), object_key, str(file_path))
            logger.info("r2_restore_ok key=%s", object_key)
    except Exception as exc:
        logger.warning("remote_restore_failed provider=%s key=%s error=%s", target, object_key, type(exc).__name__)
    return file_path


def delete_file_from_r2(object_key: str | None) -> bool:
    """Delete a dataset object from Cloudflare R2 if configured."""
    if not object_key or not r2_is_configured():
        return False
    bucket = os.getenv("R2_BUCKET", "").strip()
    try:
        _get_r2_client().delete_object(Bucket=bucket, Key=object_key)
        logger.info("r2_delete_ok key=%s", object_key)
        return True
    except Exception as exc:
        logger.warning("r2_delete_failed key=%s error=%s", object_key, type(exc).__name__)
        return False


def delete_file_from_remote(object_key: str | None, provider: str | None = None) -> bool:
    """Delete a dataset object strictly from the provider recorded for that dataset."""
    if not object_key:
        return False
    target = provider or "cloudflare_r2"
    if target == "backblaze_b2":
        if not b2_is_configured():
            return False
        bucket = os.getenv("B2_BUCKET", "").strip()
        try:
            _get_b2_client().delete_object(Bucket=bucket, Key=object_key)
            logger.info("b2_delete_ok key=%s", object_key)
            return True
        except Exception as exc:
            logger.warning("b2_delete_failed key=%s error=%s", object_key, type(exc).__name__)
            return False
    return delete_file_from_r2(object_key)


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
    r2_ready = r2_is_configured()
    b2_ready = b2_is_configured()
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
