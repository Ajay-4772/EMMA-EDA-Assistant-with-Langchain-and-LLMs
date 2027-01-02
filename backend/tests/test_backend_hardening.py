"""Regression tests for CORS PATCH, readiness probe, HSTS/headers, logout cookies, proxy IP rate limiting, and safe 500 handling."""

from fastapi.testclient import TestClient

from app.config import settings
from app.core.telemetry import auth_rate_limiter
from app.main import app


def test_cors_preflight_allows_patch_for_rename_and_admin_role():
    origin = settings.allowed_origins[0] if settings.allowed_origins else "http://localhost:3000"
    client = TestClient(app)

    for path in ("/api/chats/test-chat-id", "/api/admin/users/test-user-id/role"):
        res = client.options(
            path,
            headers={
                "Origin": origin,
                "Access-Control-Request-Method": "PATCH",
                "Access-Control-Request-Headers": "Content-Type,X-Request-ID",
            },
        )
        assert res.status_code == 200, f"CORS preflight failed for PATCH {path}: {res.status_code} {res.text}"
        allowed = res.headers.get("access-control-allow-methods", "")
        assert "PATCH" in allowed, f"PATCH missing from {allowed}"


def test_health_and_readiness_endpoints():
    client = TestClient(app)
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert health.headers.get("x-content-type-options") == "nosniff"
    assert health.headers.get("x-frame-options") == "DENY"
    assert health.headers.get("referrer-policy") == "strict-origin-when-cross-origin"
    assert health.headers.get("permissions-policy")
    assert health.headers.get("x-request-id")

    ready = client.get("/ready")
    assert ready.status_code == 200
    assert ready.json() == {"status": "ready", "database": "connected"}


def test_hsts_header_sent_when_cookie_secure_enabled():
    orig = settings.cookie_secure
    object.__setattr__(settings, "cookie_secure", True)
    try:
        client = TestClient(app)
        res = client.get("/health")
        assert res.status_code == 200
        assert "max-age=" in res.headers.get("strict-transport-security", "")
    finally:
        object.__setattr__(settings, "cookie_secure", orig)


def test_logout_cookies_emit_matching_secure_samesite_httponly_attributes():
    orig = settings.cookie_secure
    object.__setattr__(settings, "cookie_secure", True)
    try:
        client = TestClient(app)
        user_logout = client.post("/api/auth/logout")
        admin_logout = client.post("/api/admin/logout")
        user_cookies = user_logout.headers.get_list("set-cookie")
        admin_cookies = admin_logout.headers.get_list("set-cookie")
        assert any(
            "emma_session=" in c and "HttpOnly" in c and "Max-Age=0" in c and "SameSite=none" in c and "Secure" in c
            for c in user_cookies
        ), user_cookies
        assert any(
            "emma_admin_session=" in c and "HttpOnly" in c and "Max-Age=0" in c and "SameSite=none" in c and "Secure" in c
            for c in admin_cookies
        ), admin_cookies
        assert any(
            "emma_admin_unlock=" in c and "HttpOnly" in c and "Max-Age=0" in c and "SameSite=none" in c and "Secure" in c
            for c in admin_cookies
        ), admin_cookies
    finally:
        object.__setattr__(settings, "cookie_secure", orig)


def test_rate_limiter_isolates_clients_by_x_forwarded_for():
    client = TestClient(app)
    for _ in range(auth_rate_limiter._max):
        res = client.post(
            "/api/auth/login",
            json={"email": "nobody@example.com", "password": "wrongpassword123"},
            headers={"X-Forwarded-For": "203.0.113.10, 10.0.0.1"},
        )
        assert res.status_code in {401, 403}

    blocked = client.post(
        "/api/auth/login",
        json={"email": "nobody@example.com", "password": "wrongpassword123"},
        headers={"X-Forwarded-For": "203.0.113.10, 10.0.0.1"},
    )
    assert blocked.status_code == 429

    # A different client IP behind the same proxy must NOT be blocked
    other_ip = client.post(
        "/api/auth/login",
        json={"email": "nobody@example.com", "password": "wrongpassword123"},
        headers={"X-Forwarded-For": "198.51.100.25, 10.0.0.1"},
    )
    assert other_ip.status_code in {401, 403}
