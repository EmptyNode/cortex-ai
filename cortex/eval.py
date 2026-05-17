"""Retrieval and grounding evaluation harness for CortexAI."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class EvalCase:
    question: str
    expected_sources: list[str] = field(default_factory=list)
    expect_abstain: bool = False


def recall_at_k(retrieved_sources: list[str], expected_sources: list[str], k: int = 4) -> float:
    if not expected_sources:
        return 1.0
    top = set(retrieved_sources[:k])
    expected = set(expected_sources)
    return len(top & expected) / len(expected)


def precision_at_k(retrieved_sources: list[str], expected_sources: list[str], k: int = 4) -> float:
    top = retrieved_sources[:k]
    if not top:
        return 0.0
    expected = set(expected_sources)
    return sum(1 for s in top if s in expected) / len(top)


def reciprocal_rank(retrieved_sources: list[str], expected_sources: list[str]) -> float:
    expected = set(expected_sources)
    for rank, src in enumerate(retrieved_sources, start=1):
        if src in expected:
            return 1.0 / rank
    return 0.0
