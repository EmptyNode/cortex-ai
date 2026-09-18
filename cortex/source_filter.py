"""Parse inline source filter expressions like source:policy.md from queries."""
from __future__ import annotations

import re

_FILTER_RE = re.compile(r"\bsource:([A-Za-z0-9._/#-]+)")


def parse_inline_source_filters(question: str) -> tuple[str, list[str]]:
    sources = [m.group(1) for m in _FILTER_RE.finditer(question)]
    cleaned = _FILTER_RE.sub("", question)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
    return cleaned, list(dict.fromkeys(sources))
