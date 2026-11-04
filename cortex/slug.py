"""Stable slugifier for exported report filenames and source labels."""
from __future__ import annotations

import re

_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")


def slugify(text: str, max_len: int = 64) -> str:
    slug = _NON_ALNUM_RE.sub("-", text.casefold()).strip("-")
    if not slug:
        return "document"
    return slug[:max_len].strip("-") or "document"
