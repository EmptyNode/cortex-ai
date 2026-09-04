"""Token-approximate context window packing for retrieved evidence."""
from __future__ import annotations


def estimate_tokens(text: str) -> int:
    """Fast whitespace/character heuristic for prompt budget checks."""
    if not text:
        return 0
    return max(1, round(len(text.split()) * 1.3))


def fit_evidence_budget(evidence: list[dict], max_tokens: int = 1200) -> tuple[list[dict], bool]:
    """Keep top-ranked evidence items within an approximate token budget."""
    if max_tokens <= 0:
        return [], bool(evidence)
    selected: list[dict] = []
    used = 0
    truncated = False
    for item in evidence:
        cost = estimate_tokens(str(item.get("text", "")))
        if selected and used + cost > max_tokens:
            truncated = True
            break
        selected.append(item)
        used += cost
    return selected, truncated
