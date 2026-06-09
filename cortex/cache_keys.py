"""Deterministic cache key builder respecting index revisions and query options."""
from __future__ import annotations

import hashlib
import json
from typing import Any


def build_query_cache_key(namespace: str, revision: int, params: dict[str, Any]) -> str:
    canonical = json.dumps(params, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return f"cortex:{namespace}:{revision}:{digest}"
