import hashlib
import logging
import uuid
from pathlib import Path

from fastapi import UploadFile

from app.config import settings
from app.engines.duckdb_engine import SUPPORTED_FORMATS

logger = logging.getLogger("emma.uploads")

CHUNK_SIZE = 1024 * 1024  # 1 MB streaming chunks
PARQUET_MAGIC = b"PAR1"
ZIP_MAGICS = (b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08")
OLE2_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
TEXT_FORMATS = {".csv", ".tsv", ".json", ".ndjson", ".jsonl"}


def sanitize_filename(raw_name: str) -> str:
    """Strip directory components and unsafe characters from an uploaded filename."""
    # Reject path-traversal attempts explicitly after normalizing separators
    base = Path(raw_name.replace("\\", "/")).name.strip()
    if not base or base in {".", ".."}:
        raise ValueError("Invalid filename.")
    cleaned = "".join(ch for ch in base if ch.isprintable() and ch not in {'/', '\\', '\x00'})
    return cleaned[:255] or "dataset"


def validate_file_signature(suffix: str, header: bytes, total_bytes: int) -> None:
    """Verify file magic bytes / content matches the declared extension."""
    if suffix == ".parquet":
        if total_bytes < 8 or not header.startswith(PARQUET_MAGIC):
            raise ValueError("Malformed Parquet file: invalid header signature.")
    elif suffix == ".xlsx":
        if not header.startswith(ZIP_MAGICS):
            raise ValueError("Malformed Excel (.xlsx) file: invalid ZIP signature.")
    elif suffix == ".xls":
        if not (header.startswith(OLE2_MAGIC) or header.startswith(ZIP_MAGICS)):
            raise ValueError("Malformed Excel (.xls) file: invalid file signature.")
    elif suffix in TEXT_FORMATS:
        if b"\x00" in header[:4096]:
            raise ValueError(f"Invalid {suffix} file: binary content detected.")


async def save_upload_stream(file: UploadFile) -> tuple[str, Path, str, str]:
    """Stream an upload to disk while enforcing size limits, format allowlist, and content signature.

    Returns (dataset_id, saved_path, file_format, sha256_hex).
    """
    raw_name = (file.filename or "").strip()
    if not raw_name:
        raise ValueError("No filename provided.")

    safe_name = sanitize_filename(raw_name)
    suffix = Path(safe_name).suffix.lower()
    if suffix not in SUPPORTED_FORMATS:
        allowed = ", ".join(sorted(SUPPORTED_FORMATS))
        raise ValueError(f"Unsupported format '{suffix}'. Supported: {allowed}")

    dataset_id = str(uuid.uuid4())
    dest = (settings.uploads_dir / f"{dataset_id}{suffix}").resolve()
    # Defense-in-depth: confirm destination remains inside uploads_dir
    if dest.parent != settings.uploads_dir.resolve():
        raise ValueError("Invalid upload destination path.")

    hasher = hashlib.sha256()
    header = bytearray()
    total_bytes = 0

    try:
        with dest.open("wb") as out:
            while True:
                chunk = await file.read(CHUNK_SIZE)
                if not chunk:
                    break
                if len(header) < 4096:
                    header.extend(chunk[: 4096 - len(header)])
                total_bytes += len(chunk)
                if total_bytes > settings.max_upload_bytes:
                    raise ValueError(
                        f"File exceeds maximum allowed size ({settings.max_upload_bytes // (1024 * 1024)} MB)."
                    )
                hasher.update(chunk)
                out.write(chunk)
        if total_bytes == 0:
            raise ValueError("Uploaded file is empty.")
        validate_file_signature(suffix, bytes(header), total_bytes)
    except Exception as exc:
        if dest.exists():
            dest.unlink(missing_ok=True)
        logger.warning("upload_rejected suffix=%s bytes=%s reason=%s", suffix, total_bytes, type(exc).__name__)
        raise

    logger.info("upload_saved dataset_id=%s suffix=%s bytes=%s", dataset_id, suffix, total_bytes)
    return dataset_id, dest, suffix.lstrip("."), hasher.hexdigest()
