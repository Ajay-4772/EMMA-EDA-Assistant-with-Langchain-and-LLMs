"""Phase 4 & 5 tests: LLM router retries/cooldown/schema validation and privacy/redaction."""

from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from app.llm import router as llm_router
from app.llm.router import (
    LLMResponse,
    LLMRouterError,
    _is_retryable,
    _run_with_retry,
    _sanitize_error,
    reset_provider_health,
)
from app.main import app
from app.services.analyst import DatasetAnalysisPlan, _validate_plan_dict


def test_llm_retryable_vs_non_retryable_classification():
    assert _is_retryable(RuntimeError("HTTP 429: rate limit exceeded")) is True
    assert _is_retryable(RuntimeError("503 service overloaded")) is True
    assert _is_retryable(TimeoutError("timed out")) is True
    assert _is_retryable(RuntimeError("HTTP 401: invalid api key")) is False
    assert _is_retryable(RuntimeError("HTTP 400: invalid_argument")) is False


def test_llm_retry_succeeds_after_transient_429(monkeypatch):
    reset_provider_health()
    monkeypatch.setattr("app.llm.router.time.sleep", lambda _s: None)
    calls = {"n": 0}

    def flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            raise RuntimeError("HTTP 429: rate limit")
        return LLMResponse(text='{"ok": true}', provider="gemini", model="gemini-2.5-flash")

    resp = _run_with_retry("gemini", flaky, max_retries=2, base_delay=0.01)
    assert resp.attempts == 3
    assert calls["n"] == 3


def test_llm_non_retryable_fails_fast(monkeypatch):
    reset_provider_health()
    monkeypatch.setattr("app.llm.router.time.sleep", lambda _s: None)
    calls = {"n": 0}

    def bad_key():
        calls["n"] += 1
        raise RuntimeError("HTTP 401: API key not valid")

    with pytest.raises(RuntimeError, match="401"):
        _run_with_retry("gemini", bad_key, max_retries=2, base_delay=0.01)
    assert calls["n"] == 1


def test_llm_cooldown_and_secret_redaction(monkeypatch):
    reset_provider_health()
    patched = replace(llm_router.settings, gemini_api_key="AIzaSECRET_TEST_KEY_12345")
    monkeypatch.setattr(llm_router, "settings", patched)

    sanitized = _sanitize_error(RuntimeError("Request failed with key AIzaSECRET_TEST_KEY_12345"))
    assert "AIzaSECRET_TEST_KEY_12345" not in sanitized
    assert "[REDACTED]" in sanitized

    # Trigger 2 consecutive failures -> cooldown engages
    llm_router._record_failure("gemini", RuntimeError("503"))
    assert llm_router._is_in_cooldown("gemini") is False
    llm_router._record_failure("gemini", RuntimeError("503"))
    assert llm_router._is_in_cooldown("gemini") is True
    reset_provider_health()


def test_llm_plan_schema_drops_bad_chart_and_rejects_missing_sql():
    plan = _validate_plan_dict(
        {
            "sql": "SELECT COUNT(*) AS c FROM data",
            "answer": "Count computed.",
            "chart_spec": {"type": "unsupported_3d_chart", "title": "Bad"},
            "assumptions": "not-a-list",
            "followups": ["Next question", 123],
        },
        require_sql=True,
    )
    assert isinstance(plan, DatasetAnalysisPlan)
    assert plan.chart_spec is None
    assert plan.assumptions == []
    assert plan.followups == ["Next question", "123"]

    with pytest.raises(LLMRouterError):
        _validate_plan_dict({"answer": "missing sql"}, require_sql=True)


def test_user_audit_verify_endpoint_redacts_internal_hashes():
    client = TestClient(app)
    client.post("/api/auth/signup", json={"name": "PrivU", "email": "privu@example.com", "password": "Password123!"})
    res = client.get("/api/auth/audit/verify")
    assert res.status_code == 200
    body = res.json()
    assert set(body.keys()) == {"valid", "checked"}
    assert "last_hash" not in body
    assert "broken_at_id" not in body
