"""Shared input validation and path/source sanitization helpers."""
from __future__ import annotations

import re

_SOURCE_SAFE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/#-]{0,199}$")


def sanitize_source_name(raw: str) -> str:
    cleaned = raw.strip().replace("\\", "/")
    if not cleaned or ".." in cleaned:
        raise ValueError("Invalid source identifier")
    if len(cleaned) > 200:
        raise ValueError("Source identifier exceeds 200 characters")
    return cleaned


def is_safe_source_token(value: str) -> bool:
    return bool(_SOURCE_SAFE_RE.match(value)) and ".." not in value
