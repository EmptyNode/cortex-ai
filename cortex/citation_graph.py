"""Compute source co-occurrence statistics across verified citations."""
from __future__ import annotations

from collections import Counter
from itertools import combinations


def source_cooccurrence(records: list[dict]) -> dict[str, int]:
    """Count pairs of sources cited together within the same answer."""
    counts: Counter[str] = Counter()
    for rec in records:
        sources = sorted({str(c.get("source", "")) for c in (rec.get("citations") or []) if c.get("source")})
        for a, b in combinations(sources, 2):
            counts[f"{a} <-> {b}"] += 1
    return dict(counts.most_common())
