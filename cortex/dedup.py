"""Exact and normalized text deduplication helpers for ingestion."""
from __future__ import annotations

import hashlib
from typing import Iterable

from .models import Chunk
from .text import normalize_text


def content_fingerprint(text: str) -> str:
    canonical = normalize_text(text).casefold()
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def deduplicate_chunks(items: Iterable[Chunk]) -> tuple[list[Chunk], int]:
    """Remove duplicate chunks with identical normalized content."""
    seen: set[str] = set()
    unique: list[Chunk] = []
    dropped = 0
    for item in items:
        fp = content_fingerprint(item.text)
        if fp in seen:
            dropped += 1
            continue
        seen.add(fp)
        unique.append(item)
    return unique, dropped
