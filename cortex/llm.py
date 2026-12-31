"""Multi-provider LLM factory for CortexAI (Gemini native REST, OpenAI, OpenRouter)."""
from __future__ import annotations

import json
from typing import Any, Callable

import httpx

PROVIDER_DEFAULTS: dict[str, dict[str, str | None]] = {
    "openai": {
        "model": "gpt-4o-mini",
        "base_url": None,
    },
    "gemini": {
        "model": "gemini-3.5-flash-lite",
        "base_url": "https://generativelanguage.googleapis.com/v1beta",
    },
    "openrouter": {
        "model": "openai/gpt-4o-mini",
        "base_url": "https://openrouter.ai/api/v1",
    },
}


class _TextResponse:
    def __init__(self, content: str) -> None:
        self.content = content


def resolve_llm_config(settings: Any) -> dict[str, Any]:
    requested = (getattr(settings, "llm_provider", "auto") or "auto").strip().lower()
    candidates = ("openai", "gemini", "openrouter") if requested == "auto" else (requested,)

    for provider in candidates:
        if provider == "openai":
            api_key = getattr(settings, "openai_api_key", None)
        elif provider == "gemini":
            api_key = getattr(settings, "gemini_api_key", None)
        elif provider == "openrouter":
            api_key = getattr(settings, "openrouter_api_key", None)
        else:
            api_key = None

        if api_key:
            defaults = PROVIDER_DEFAULTS[provider]
            return {
                "active": True,
                "provider": provider,
                "api_key": api_key,
                "model": getattr(settings, "llm_model", None) or defaults["model"],
                "base_url": getattr(settings, "llm_base_url", None) or defaults["base_url"],
                "timeout_seconds": int(getattr(settings, "llm_timeout_seconds", 30) or 30),
            }

    return {
        "active": False,
        "provider": "offline",
        "api_key": None,
        "model": None,
        "base_url": None,
        "timeout_seconds": int(getattr(settings, "llm_timeout_seconds", 30) or 30),
    }


def get_llm_status(settings: Any) -> dict[str, Any]:
    resolved = resolve_llm_config(settings)
    return {
        "active": resolved["active"],
        "provider": resolved["provider"],
        "model": resolved["model"],
    }


def _extract_gemini_error(raw_text: str, status_code: int) -> str:
    try:
        parsed = json.loads(raw_text)
        err_obj = parsed[0].get("error") if isinstance(parsed, list) and parsed else parsed.get("error")
        if isinstance(err_obj, dict) and err_obj.get("message"):
            return f"Gemini API error ({status_code}): {err_obj['message']}"
    except Exception:
        pass
    snippet = raw_text.strip()[:300]
    return f"Gemini API error ({status_code}): {snippet}" if snippet else f"Gemini API error ({status_code})"


class GeminiNativeModel:
    """Calls Google Gemini native generateContent API directly with clear error reporting."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-3.5-flash-lite",
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        timeout_seconds: int = 30,
        post_fn: Callable[..., Any] | None = None,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/").removesuffix("/openai")
        self.timeout_seconds = timeout_seconds
        self._post_fn = post_fn

    def invoke(self, messages: list[Any]) -> _TextResponse:
        system_parts: list[str] = []
        contents: list[dict[str, Any]] = []

        for msg in messages:
            if isinstance(msg, (tuple, list)) and len(msg) >= 2:
                role, text = msg[0], msg[1]
            else:
                role, text = getattr(msg, "role", "user"), getattr(msg, "content", "")
            content_str = str(text)
            if role == "system":
                system_parts.append(content_str)
            else:
                contents.append({
                    "role": "model" if role in {"assistant", "ai"} else "user",
                    "parts": [{"text": content_str}],
                })

        payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": {"temperature": 0},
        }
        if system_parts:
            payload["system_instruction"] = {"parts": [{"text": "\n".join(system_parts)}]}

        endpoint = f"{self.base_url}/models/{self.model}:generateContent"
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self.api_key,
        }

        if self._post_fn is not None:
            response = self._post_fn(endpoint, headers=headers, json=payload, timeout=self.timeout_seconds)
        else:
            response = httpx.post(endpoint, headers=headers, json=payload, timeout=self.timeout_seconds)

        if response.status_code >= 400:
            raise RuntimeError(_extract_gemini_error(response.text, response.status_code))

        data = response.json()
        candidates = data.get("candidates") or []
        parts = ((candidates[0].get("content") or {}).get("parts") or []) if candidates else []
        text = "\n".join(str(p.get("text", "")) for p in parts if p.get("text")).strip()
        if not text:
            reason = (candidates[0].get("finishReason") if candidates else None) or "empty"
            raise RuntimeError(f"Gemini returned no text output ({reason})")
        return _TextResponse(text)


def create_llm_model(settings: Any) -> tuple[Any | None, dict[str, Any]]:
    resolved = resolve_llm_config(settings)
    if not resolved["active"]:
        return None, {"active": False, "provider": "offline", "model": None}

    if resolved["provider"] == "gemini":
        model = GeminiNativeModel(
            api_key=resolved["api_key"],
            model=resolved["model"],
            base_url=resolved["base_url"],
            timeout_seconds=resolved["timeout_seconds"],
        )
        return model, {"active": True, "provider": "gemini", "model": resolved["model"]}

    from langchain_openai import ChatOpenAI

    kwargs: dict[str, Any] = {
        "api_key": resolved["api_key"],
        "model": resolved["model"],
        "temperature": 0,
        "timeout": resolved["timeout_seconds"],
    }
    if resolved["base_url"]:
        kwargs["base_url"] = resolved["base_url"]
    return ChatOpenAI(**kwargs), {
        "active": True,
        "provider": resolved["provider"],
        "model": resolved["model"],
    }
