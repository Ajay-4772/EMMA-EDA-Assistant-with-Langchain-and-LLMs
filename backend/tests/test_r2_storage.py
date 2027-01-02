"""Tests for Cloudflare R2 S3-compatible storage adapter (mocked client, zero network)."""

from pathlib import Path

from app.engines import storage_router


class _FakeS3Client:
    def __init__(self) -> None:
        self.objects: dict[tuple[str, str], bytes] = {}

    def upload_file(self, filename: str, bucket: str, key: str) -> None:
        self.objects[(bucket, key)] = Path(filename).read_bytes()

    def download_file(self, bucket: str, key: str, filename: str) -> None:
        data = self.objects[(bucket, key)]
        Path(filename).write_bytes(data)

    def delete_object(self, Bucket: str, Key: str) -> None:
        self.objects.pop((Bucket, Key), None)


def test_r2_fails_safe_when_unconfigured(monkeypatch, tmp_path: Path):
    for var in ("R2_ENDPOINT_URL", "R2_BUCKET", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY"):
        monkeypatch.delenv(var, raising=False)
    sample = tmp_path / "data.parquet"
    sample.write_bytes(b"PAR1test")

    meta = storage_router.upload_file_to_r2(sample, "workspaces/w1/datasets/d1.parquet")
    assert meta == {"remote_synced": False, "provider": "local", "object_key": None}
    assert storage_router.delete_file_from_r2("workspaces/w1/datasets/d1.parquet") is False


def test_r2_upload_restore_after_restart_and_delete(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("R2_ENDPOINT_URL", "https://example.r2.cloudflarestorage.com")
    monkeypatch.setenv("R2_BUCKET", "emma-test")
    monkeypatch.setenv("R2_ACCESS_KEY_ID", "test-key")
    monkeypatch.setenv("R2_SECRET_ACCESS_KEY", "test-secret")

    fake = _FakeS3Client()
    monkeypatch.setattr(storage_router, "_get_r2_client", lambda: fake)

    local_file = tmp_path / "d1.parquet"
    local_file.write_bytes(b"PAR1payload123")
    key = "workspaces/w1/datasets/d1.parquet"

    up = storage_router.upload_file_to_r2(local_file, key)
    assert up == {"remote_synced": True, "provider": "cloudflare_r2", "object_key": key}
    assert ("emma-test", key) in fake.objects

    # Simulate ephemeral disk wipe (Render restart)
    local_file.unlink()
    assert not local_file.exists()

    restored = storage_router.ensure_local_copy(local_file, key)
    assert restored.exists()
    assert restored.read_bytes() == b"PAR1payload123"

    assert storage_router.delete_file_from_r2(key) is True
    assert ("emma-test", key) not in fake.objects
