"""Structured audit report generator summarizing grounded Q&A verification."""
from __future__ import annotations

from .citations import find_unsupported_sentences, lexical_grounding_score, sentence_citation_coverage


def build_verification_audit(answer: str, evidence: list[dict]) -> dict:
    coverage = sentence_citation_coverage(answer)
    grounding = lexical_grounding_score(answer, evidence)
    flagged = find_unsupported_sentences(answer, evidence)
    status = "pass" if coverage == 1.0 and grounding["score"] >= 0.6 and not flagged else "review"
    return {
        "status": status,
        "citation_coverage": coverage,
        "grounding_score": grounding["score"],
        "unsupported_sentences": flagged,
        "unsupported_terms": grounding["unsupported_terms"],
    }
