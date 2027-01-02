"""$0 Cost-Optimized LLM Router with bounded retries, exponential backoff,
per-provider cooldown health tracking, and secret-safe error reporting.

Priority order (configurable via LLM_PROVIDER_ORDER):
1. Google Gemini API free tier (current `google-genai` SDK)
2. Groq API free tier (ultra-fast open models)
3. Ollama (100% free & offline local models)
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable

import httpx

from app.config import settings

logger = logging.getLogger("emma.llm")

_RETRYABLE_TOKENS = (
    "429",
    "502",
    "503",
    "504",
    "rate limit",
    "resource_exhausted",
    "quota",
    "timeout",
    "timed out",
    "overloaded",
    "temporarily unavailable",
)
_NON_RETRYABLE_TOKENS = (
    "400",
    "401",
    "403",
    "invalid_argument",
    "api key not valid",
    "permission_denied",
    "unauthorized",
)


class LLMRouterError(RuntimeError):
    pass


@dataclass
class LLMResponse:
    text: str
    provider: str
    model: str
    attempts: int = 1


@dataclass
class _ProviderHealth:
    consecutive_failures: int = 0
    cooldown_until: float = 0.0
    last_error_type: str = ""
    last_success_at: float | None = None


_health_lock = threading.Lock()
_health_state: dict[str, _ProviderHealth] = {
    "gemini": _ProviderHealth(),
    "groq": _ProviderHealth(),
    "ollama": _ProviderHealth(),
}


def reset_provider_health() -> None:
    """Reset in-memory provider health state (useful in tests)."""
    with _health_lock:
        for state in _health_state.values():
            state.consecutive_failures = 0
            state.cooldown_until = 0.0
            state.last_error_type = ""
            state.last_success_at = None


def _is_in_cooldown(provider: str) -> bool:
    with _health_lock:
        state = _health_state.get(provider)
        return bool(state and state.cooldown_until > time.time())


def _record_success(provider: str) -> None:
    with _health_lock:
        state = _health_state.setdefault(provider, _ProviderHealth())
        state.consecutive_failures = 0
        state.cooldown_until = 0.0
        state.last_error_type = ""
        state.last_success_at = time.time()


def _record_failure(provider: str, exc: Exception, cooldown_seconds: float = 30.0) -> None:
    with _health_lock:
        state = _health_state.setdefault(provider, _ProviderHealth())
        state.consecutive_failures += 1
        state.last_error_type = type(exc).__name__
        if state.consecutive_failures >= 2:
            state.cooldown_until = time.time() + min(cooldown_seconds * state.consecutive_failures, 300.0)


def _is_retryable(exc: Exception) -> bool:
    if isinstance(exc, (httpx.TimeoutException, httpx.ConnectError, TimeoutError)):
        return True
    msg = str(exc).lower()
    if any(tok in msg for tok in _NON_RETRYABLE_TOKENS):
        return False
    return any(tok in msg for tok in _RETRYABLE_TOKENS)


def _sanitize_error(exc: Exception) -> str:
    text = str(exc)
    for secret in (settings.gemini_api_key, settings.groq_api_key):
        if secret and secret in text:
            text = text.replace(secret, "[REDACTED]")
    return text[:220]


def _run_with_retry(
    provider: str,
    fn: Callable[[], LLMResponse],
    *,
    max_retries: int = 2,
    base_delay: float = 0.4,
) -> LLMResponse:
    last_err: Exception | None = None
    attempts = 0
    for attempt in range(max_retries + 1):
        attempts += 1
        try:
            resp = fn()
            resp.attempts = attempts
            _record_success(provider)
            logger.info("llm_ok provider=%s model=%s attempts=%s", provider, resp.model, attempts)
            return resp
        except Exception as exc:
            last_err = exc
            if attempt >= max_retries or not _is_retryable(exc):
                break
            delay = base_delay * (2 ** attempt)
            logger.warning(
                "llm_retry provider=%s attempt=%s delay=%.2fs error=%s",
                provider,
                attempt + 1,
                delay,
                type(exc).__name__,
            )
            time.sleep(delay)

    assert last_err is not None
    _record_failure(provider, last_err)
    raise last_err


def _ollama_is_reachable() -> bool:
    if not settings.ollama_enabled:
        return False
    try:
        with httpx.Client(timeout=1.2) as client:
            r = client.get(f"{settings.ollama_url}/api/tags")
            return r.status_code == 200
    except Exception:
        return False


def provider_status() -> list[dict[str, Any]]:
    ollama_ok = _ollama_is_reachable()
    with _health_lock:
        snapshot = {k: (v.consecutive_failures, v.cooldown_until > time.time(), v.last_error_type) for k, v in _health_state.items()}

    def _entry(pid: str, name: str, configured: bool, model: str, ok_status: str, off_status: str) -> dict[str, Any]:
        failures, cooling, last_err = snapshot.get(pid, (0, False, ""))
        return {
            "id": pid,
            "name": name,
            "configured": configured,
            "model": model,
            "status": "cooldown" if (configured and cooling) else (ok_status if configured else off_status),
            "consecutive_failures": failures,
            "last_error_type": last_err or None,
        }

    return [
        _entry("gemini", "Google Gemini (Free Tier)", bool(settings.gemini_api_key), settings.gemini_model, "connected", "not_configured"),
        _entry("groq", "Groq (Free Tier)", bool(settings.groq_api_key), settings.groq_model, "connected", "not_configured"),
        _entry("ollama", "Ollama (Local Offline)", ollama_ok, settings.ollama_model, "connected", "not_connected"),
    ]


def generate_json(prompt: str, system_prompt: str = "") -> tuple[dict[str, Any], str, str]:
    """Ask the first available free LLM provider to return a strict JSON object."""
    resp = generate_text(prompt=prompt, system_prompt=system_prompt)
    parsed = _extract_json(resp.text)
    return parsed, resp.provider, resp.model


def generate_text(prompt: str, system_prompt: str = "") -> LLMResponse:
    errors: list[str] = []

    for provider in settings.llm_provider_order:
        if provider == "gemini" and settings.gemini_api_key:
            if _is_in_cooldown("gemini"):
                errors.append("gemini: temporarily in cooldown")
                continue
            try:
                return _run_with_retry("gemini", lambda: _call_gemini(prompt, system_prompt))
            except Exception as exc:
                errors.append(f"gemini: {_sanitize_error(exc)}")
        elif provider == "groq" and settings.groq_api_key:
            if _is_in_cooldown("groq"):
                errors.append("groq: temporarily in cooldown")
                continue
            try:
                return _run_with_retry("groq", lambda: _call_groq(prompt, system_prompt))
            except Exception as exc:
                errors.append(f"groq: {_sanitize_error(exc)}")
        elif provider == "ollama" and settings.ollama_enabled:
            if _is_in_cooldown("ollama"):
                errors.append("ollama: temporarily in cooldown")
                continue
            try:
                return _run_with_retry("ollama", lambda: _call_ollama(prompt, system_prompt), max_retries=1)
            except Exception as exc:
                errors.append(f"ollama: {_sanitize_error(exc)}")

    if not errors:
        raise LLMRouterError(
            "No free LLM provider is configured. Set GEMINI_API_KEY, GROQ_API_KEY, or start Ollama locally."
        )
    raise LLMRouterError("All LLM providers failed: " + " | ".join(errors))


def _call_gemini(prompt: str, system_prompt: str) -> LLMResponse:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=settings.gemini_api_key)
    candidates = [settings.gemini_model, "gemini-2.5-flash", "gemini-2.0-flash"]
    deduped = list(dict.fromkeys(c for c in candidates if c))
    last_err: Exception | None = None

    for model_name in deduped:
        try:
            config = types.GenerateContentConfig(
                temperature=0.1,
                max_output_tokens=1400,
                system_instruction=system_prompt or None,
                response_mime_type="application/json",
            )
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=config,
            )
            text = (response.text or "").strip()
            if text:
                return LLMResponse(text=text, provider="gemini", model=model_name)
        except Exception as exc:
            last_err = exc
    raise RuntimeError(_sanitize_error(last_err or RuntimeError("Empty Gemini response")))


def _call_groq(prompt: str, system_prompt: str) -> LLMResponse:
    messages: list[dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    with httpx.Client(timeout=45.0) as client:
        resp = client.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {settings.groq_api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": settings.groq_model,
                "messages": messages,
                "temperature": 0.1,
                "max_tokens": 1400,
                "response_format": {"type": "json_object"},
            },
        )
    if resp.status_code != 200:
        raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:240]}")
    text = resp.json()["choices"][0]["message"]["content"].strip()
    return LLMResponse(text=text, provider="groq", model=settings.groq_model)


def _call_ollama(prompt: str, system_prompt: str) -> LLMResponse:
    full_prompt = f"{system_prompt}\n\n{prompt}" if system_prompt else prompt
    with httpx.Client(timeout=60.0) as client:
        resp = client.post(
            f"{settings.ollama_url}/api/generate",
            json={
                "model": settings.ollama_model,
                "prompt": full_prompt,
                "stream": False,
                "format": "json",
                "options": {"temperature": 0.1},
            },
        )
    if resp.status_code != 200:
        raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:240]}")
    text = resp.json().get("response", "").strip()
    if not text:
        raise RuntimeError("Empty Ollama response")
    return LLMResponse(text=text, provider="ollama", model=settings.ollama_model)


def _extract_json(raw: str) -> dict[str, Any]:
    text = raw.strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if fence:
        text = fence.group(1).strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise LLMRouterError("LLM did not return valid JSON.")
        try:
            data = json.loads(text[start : end + 1])
        except json.JSONDecodeError as exc:
            raise LLMRouterError("LLM did not return valid JSON.") from exc
    if not isinstance(data, dict):
        raise LLMRouterError("Expected a JSON object from LLM.")
    return data
