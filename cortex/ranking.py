"""Score fusion and diversity reranking algorithms."""
from __future__ import annotations

from typing import Sequence

from .embeddings import cosine_similarity


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[tuple[str, float]]],
    k: int = 60,
    weights: Sequence[float] | None = None,
) -> list[tuple[str, float]]:
    """Combine multiple ranked (doc_id, score) lists via weighted RRF."""
    if not rankings:
        return []
    if weights is not None and len(weights) != len(rankings):
        raise ValueError("weights length must match rankings length")
    fused: dict[str, float] = {}
    for idx, ranking in enumerate(rankings):
        w = 1.0 if weights is None else float(weights[idx])
        for rank, (doc_id, _) in enumerate(ranking, start=1):
            fused[doc_id] = fused.get(doc_id, 0.0) + w / (k + rank)
    return sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))


def min_max_normalize(scores: dict[str, float]) -> dict[str, float]:
    """Normalize arbitrary positive scores into [0, 1]."""
    if not scores:
        return {}
    values = list(scores.values())
    lo, hi = min(values), max(values)
    if hi == lo:
        return {k: 1.0 for k in scores}
    span = hi - lo
    return {k: (v - lo) / span for k, v in scores.items()}


def mmr_rerank(
    candidates: Sequence[tuple[str, float, Sequence[float]]],
    k: int = 4,
    lambda_mult: float = 0.7,
) -> list[tuple[str, float]]:
    """Select diverse top-k results using Maximal Marginal Relevance."""
    if not candidates or k <= 0:
        return []
    pool = list(candidates)
    selected: list[tuple[str, float, Sequence[float]]] = []
    while pool and len(selected) < k:
        best_idx = 0
        best_val = float("-inf")
        for idx, (_, rel, vec) in enumerate(pool):
            if not selected:
                val = rel
            else:
                redundancy = max(cosine_similarity(vec, s_vec) for _, _, s_vec in selected)
                val = lambda_mult * rel - (1.0 - lambda_mult) * redundancy
            if val > best_val:
                best_val = val
                best_idx = idx
        selected.append(pool.pop(best_idx))
    return [(doc_id, score) for doc_id, score, _ in selected]
