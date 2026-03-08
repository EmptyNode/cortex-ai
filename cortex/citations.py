"""Citation extraction, ID verification, and heuristic grounding checks."""
from __future__ import annotations

import re

UUID_CITATION_RE = re.compile(r"\[([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})\]", re.IGNORECASE)


def extract_citation_ids(text: str) -> list[str]:
    """Extract unique bracketed UUID citation IDs preserving order of appearance."""
    seen: set[str] = set()
    ordered: list[str] = []
    for match in UUID_CITATION_RE.findall(text):
        cid = match.lower()
        if cid not in seen:
            seen.add(cid)
            ordered.append(cid)
    return ordered
