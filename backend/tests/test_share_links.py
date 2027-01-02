"""Security & functional tests for signed read-only shareable report links."""

from fastapi.testclient import TestClient

from app.core.security import create_share_token
from app.main import app


def test_share_link_lifecycle_isolation_and_redaction():
    owner = TestClient(app)
    other = TestClient(app)
    anon = TestClient(app)

    owner.post("/api/auth/signup", json={"name": "Owner", "email": "share-owner@example.com", "password": "Password123!"})
    other.post("/api/auth/signup", json={"name": "Other", "email": "share-other@example.com", "password": "Password123!"})

    ws_id = owner.get("/api/workspaces").json()["workspaces"][0]["id"]
    chat = owner.post("/api/chats", json={"workspace_id": ws_id, "title": "Q4 Board Report"}).json()
    chat_id = chat["id"]

    # Non-owner cannot generate a share link for owner's chat
    assert other.post(f"/api/chats/{chat_id}/share").status_code == 404

    # Owner generates a signed share token
    share_res = owner.post(f"/api/chats/{chat_id}/share")
    assert share_res.status_code == 200
    token = share_res.json()["token"]
    assert share_res.json()["expires_in_seconds"] == 604800

    # Anonymous viewer can read the public report without logging in
    pub = anon.get(f"/api/shared/{token}")
    assert pub.status_code == 200
    body = pub.json()
    assert body["title"] == "Q4 Board Report"
    # No internal tenant identifiers leaked
    assert "owner_id" not in body
    assert "workspace_id" not in body
    assert "dataset_id" not in body

    # Tampered token rejected
    tampered = token[:-4] + ("AAAA" if not token.endswith("AAAA") else "BBBB")
    assert anon.get(f"/api/shared/{tampered}").status_code == 401

    # Expired token rejected
    expired_token = create_share_token(chat_id, "fake-owner", ttl_seconds=-10)
    assert anon.get(f"/api/shared/{expired_token}").status_code == 401

    # Regular session JWT cannot be replayed as a share token
    session_cookie = owner.cookies.get("emma_session")
    assert session_cookie
    assert anon.get(f"/api/shared/{session_cookie}").status_code == 401

    # Deleting the chat immediately invalidates the share link
    assert owner.delete(f"/api/chats/{chat_id}").status_code == 200
    assert anon.get(f"/api/shared/{token}").status_code == 404
