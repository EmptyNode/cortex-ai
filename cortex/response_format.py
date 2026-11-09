"""Consistent JSON response helpers for answer cards and metadata."""
from __future__ import annotations


def compact_citation(cite: dict) -> dict:
    out = {
        "id": cite.get("id"),
        "source": cite.get("source"),
        "score": cite.get("score"),
    }
    if cite.get("section"):
        out["section"] = cite["section"]
    if cite.get("snippet"):
        out["snippet"] = cite["snippet"]
    if cite.get("safety_flags"):
        out["safety_flags"] = cite["safety_flags"]
    return out


def format_answer_summary(result: dict) -> dict:
    return {
        "mode": result.get("mode", "abstain"),
        "confidence": result.get("confidence", 0.0),
        "citation_count": len(result.get("citations") or []),
        "citations": [compact_citation(c) for c in (result.get("citations") or [])],
        "abstain_reason": result.get("abstain_reason"),
    }
