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
