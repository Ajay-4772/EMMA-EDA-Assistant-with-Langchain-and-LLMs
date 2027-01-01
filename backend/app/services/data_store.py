import hashlib
import uuid
from pathlib import Path

from fastapi import UploadFile

from app.config import settings
from app.engines.duckdb_engine import SUPPORTED_FORMATS

CHUNK_SIZE = 1024 * 1024  # 1 MB streaming chunks


async def save_upload_stream(file: UploadFile) -> tuple[str, Path, str, str]:
    """Stream an upload to disk while enforcing size limits and format allowlist.

    Returns (dataset_id, saved_path, file_format, sha256_hex).
    """
    filename = (file.filename or "").strip()
    if not filename:
        raise ValueError("No filename provided.")

    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_FORMATS:
        allowed = ", ".join(sorted(SUPPORTED_FORMATS))
        raise ValueError(f"Unsupported format '{suffix}'. Supported: {allowed}")

    dataset_id = str(uuid.uuid4())
    dest = settings.uploads_dir / f"{dataset_id}{suffix}"
    hasher = hashlib.sha256()
    total_bytes = 0

    try:
        with dest.open("wb") as out:
            while True:
                chunk = await file.read(CHUNK_SIZE)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > settings.max_upload_bytes:
                    raise ValueError(
                        f"File exceeds maximum allowed size ({settings.max_upload_bytes // (1024 * 1024)} MB)."
                    )
                hasher.update(chunk)
                out.write(chunk)
        if total_bytes == 0:
            raise ValueError("Uploaded file is empty.")
    except Exception:
        if dest.exists():
            dest.unlink(missing_ok=True)
        raise

    return dataset_id, dest, suffix.lstrip("."), hasher.hexdigest()
