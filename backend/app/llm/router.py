"""$0 Cost-Optimized LLM Router.

Priority order (configurable via LLM_PROVIDER_ORDER):
1. Google Gemini API free tier (current `google-genai` SDK)
2. Groq API free tier (ultra-fast open models)
3. Ollama (100% free & offline local models)
"""

import json
import re
from dataclasses import dataclass
from typing import Any

import httpx

from app.config import settings


class LLMRouterError(RuntimeError):
    pass


@dataclass
class LLMResponse:
    text: str
    provider: str
    model: str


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
    return [
        {
            "id": "gemini",
            "name": "Google Gemini (Free Tier)",
            "configured": bool(settings.gemini_api_key),
            "model": settings.gemini_model,
            "status": "connected" if settings.gemini_api_key else "not_configured",
        },
        {
            "id": "groq",
            "name": "Groq (Free Tier)",
            "configured": bool(settings.groq_api_key),
            "model": settings.groq_model,
            "status": "connected" if settings.groq_api_key else "not_configured",
        },
        {
            "id": "ollama",
            "name": "Ollama (Local Offline)",
            "configured": ollama_ok,
            "model": settings.ollama_model,
            "status": "connected" if ollama_ok else "not_connected",
        },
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
            try:
                return _call_gemini(prompt, system_prompt)
            except Exception as exc:
                errors.append(f"gemini: {exc}")
        elif provider == "groq" and settings.groq_api_key:
            try:
                return _call_groq(prompt, system_prompt)
            except Exception as exc:
                errors.append(f"groq: {exc}")
        elif provider == "ollama" and settings.ollama_enabled:
            try:
                return _call_ollama(prompt, system_prompt)
            except Exception as exc:
                errors.append(f"ollama: {exc}")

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
    raise RuntimeError(str(last_err or "Empty Gemini response"))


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
    # Strip markdown fences if a provider wrapped JSON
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
        data = json.loads(text[start : end + 1])
    if not isinstance(data, dict):
        raise LLMRouterError("Expected a JSON object from LLM.")
    return data
