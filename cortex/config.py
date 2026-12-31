"""Typed runtime configuration loader for CortexAI."""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Mapping


def _parse_int(raw: str | None, default: int, name: str, minimum: int, maximum: int) -> int:
    if raw is None or raw.strip() == "":
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"Invalid {name}: expected integer") from exc
    if not minimum <= value <= maximum:
        raise ValueError(f"Invalid {name}: expected value between {minimum} and {maximum}")
    return value


def _parse_float(raw: str | None, default: float, name: str, minimum: float, maximum: float) -> float:
    if raw is None or raw.strip() == "":
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"Invalid {name}: expected float") from exc
    if not minimum <= value <= maximum:
        raise ValueError(f"Invalid {name}: expected value between {minimum} and {maximum}")
    return value


def _opt(raw: str | None) -> str | None:
    if raw is None:
        return None
    cleaned = raw.strip()
    return cleaned or None


@dataclass(frozen=True)
class Settings:
    host: str = "127.0.0.1"
    port: int = 8000
    llm_provider: str = "auto"
    openai_api_key: str | None = None
    gemini_api_key: str | None = None
    openrouter_api_key: str | None = None
    llm_model: str | None = None
    llm_base_url: str | None = None
    llm_timeout_seconds: int = 30
    qdrant_url: str | None = None
    qdrant_api_key: str | None = None
    qdrant_collection: str = "cortex_chunks"
    redis_url: str | None = None
    cortex_api_key: str | None = None
    cache_ttl_seconds: int = 300
    cache_max_entries: int = 256
    chunk_size: int = 100
    chunk_overlap: int = 20
    default_top_k: int = 4
    min_score: float = 0.12
    hybrid_alpha: float = 0.5
    rate_limit_max: int = 120
    rate_limit_window_seconds: int = 60

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "Settings":
        src = os.environ if env is None else env
        chunk_size = _parse_int(src.get("CHUNK_SIZE"), 100, "CHUNK_SIZE", 10, 2000)
        chunk_overlap = _parse_int(src.get("CHUNK_OVERLAP"), 20, "CHUNK_OVERLAP", 0, chunk_size - 1)
        host = (src.get("CORTEX_HOST") or "127.0.0.1").strip()
        if not host:
            raise ValueError("Invalid CORTEX_HOST: cannot be empty")
        llm_provider = (src.get("LLM_PROVIDER") or "auto").strip().lower()
        if llm_provider not in {"auto", "openai", "gemini", "openrouter"}:
            raise ValueError("Invalid LLM_PROVIDER: expected auto, openai, gemini, or openrouter")
        return cls(
            host=host,
            port=_parse_int(src.get("CORTEX_PORT") or src.get("PORT"), 8000, "CORTEX_PORT", 1, 65535),
            llm_provider=llm_provider,
            openai_api_key=_opt(src.get("OPENAI_API_KEY")),
            gemini_api_key=_opt(src.get("GEMINI_API_KEY")),
            openrouter_api_key=_opt(src.get("OPENROUTER_API_KEY")),
            llm_model=_opt(src.get("LLM_MODEL")),
            llm_base_url=_opt(src.get("LLM_BASE_URL")),
            llm_timeout_seconds=_parse_int(src.get("LLM_TIMEOUT_SECONDS"), 30, "LLM_TIMEOUT_SECONDS", 1, 180),
            qdrant_url=_opt(src.get("QDRANT_URL")),
            qdrant_api_key=_opt(src.get("QDRANT_API_KEY")),
            qdrant_collection=(src.get("QDRANT_COLLECTION") or "cortex_chunks").strip(),
            redis_url=_opt(src.get("REDIS_URL")),
            cortex_api_key=_opt(src.get("CORTEX_API_KEY")),
            cache_ttl_seconds=_parse_int(src.get("CACHE_TTL_SECONDS"), 300, "CACHE_TTL_SECONDS", 1, 86400),
            cache_max_entries=_parse_int(src.get("CACHE_MAX_ENTRIES"), 256, "CACHE_MAX_ENTRIES", 1, 10000),
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            default_top_k=_parse_int(src.get("DEFAULT_TOP_K"), 4, "DEFAULT_TOP_K", 1, 25),
            min_score=_parse_float(src.get("MIN_SCORE"), 0.12, "MIN_SCORE", 0.0, 1.0),
            hybrid_alpha=_parse_float(src.get("HYBRID_ALPHA"), 0.5, "HYBRID_ALPHA", 0.0, 1.0),
            rate_limit_max=_parse_int(src.get("RATE_LIMIT_MAX"), 120, "RATE_LIMIT_MAX", 1, 10000),
            rate_limit_window_seconds=_parse_int(src.get("RATE_LIMIT_WINDOW_SECONDS"), 60, "RATE_LIMIT_WINDOW_SECONDS", 1, 3600),
        )

    def public_summary(self) -> dict:
        """Return non-secret configuration fields safe for /health diagnostics."""
        from .llm import get_llm_status

        llm = get_llm_status(self)
        return {
            "llm_enabled": llm["active"],
            "llm_provider": llm["provider"],
            "llm_model": llm["model"],
            "store_mode": "qdrant" if self.qdrant_url else "local",
            "cache_mode": "redis" if (self.redis_url and not self.qdrant_url) else "memory",
            "auth_required": self.cortex_api_key is not None,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "default_top_k": self.default_top_k,
            "min_score": self.min_score,
            "hybrid_alpha": self.hybrid_alpha,
        }
