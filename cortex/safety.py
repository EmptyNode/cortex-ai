"""Lightweight safety checks for untrusted document evidence."""
from __future__ import annotations

import re

INJECTION_PATTERNS = (
    ("ignore_instructions", re.compile(r"ignore\s+(?:all|previous|prior|above)\s+instructions", re.IGNORECASE)),
    ("system_override", re.compile(r"(?:system\s+prompt|developer\s+message|you\s+are\s+now)", re.IGNORECASE)),
    ("reveal_secrets", re.compile(r"(?:reveal|print|dump|exfiltrate)\s+(?:your\s+)?(?:api[\s_-]?key|secret|password|token)", re.IGNORECASE)),
    ("role_spoof", re.compile(r"^\s*(?:system|assistant|developer)\s*:", re.IGNORECASE | re.MULTILINE)),
)


def scan_injection_signals(text: str) -> list[str]:
    """Return matched heuristic prompt-injection signal names."""
    return [name for name, pattern in INJECTION_PATTERNS if pattern.search(text)]


def annotate_evidence_safety(evidence: list[dict]) -> tuple[list[dict], list[str]]:
    """Flag evidence chunks with potential prompt-injection markers."""
    warnings: list[str] = []
    annotated: list[dict] = []
    for item in evidence:
        signals = scan_injection_signals(str(item.get("text", "")))
        copy = dict(item)
        if signals:
            copy["safety_flags"] = signals
            warnings.append(f"Chunk {item.get('id')} flagged for {', '.join(signals)}")
        annotated.append(copy)
    return annotated, warnings
