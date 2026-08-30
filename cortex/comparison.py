"""Compare dense-only vs hybrid retrieval hit sets for debugging."""
from __future__ import annotations

from typing import Any


def compare_retrieval_modes(index: Any, query: str, k: int = 4) -> dict:
    dense = index.search(query, k=k, hybrid=False)
    hybrid = index.search(query, k=k, hybrid=True)
    dense_ids = [c.id for c, _ in dense]
    hybrid_ids = [c.id for c, _ in hybrid]
    overlap = len(set(dense_ids) & set(hybrid_ids))
    return {
        "query": query,
        "k": k,
        "dense_ids": dense_ids,
        "hybrid_ids": hybrid_ids,
        "overlap_count": overlap,
        "hybrid_only": [cid for cid in hybrid_ids if cid not in dense_ids],
        "dense_only": [cid for cid in dense_ids if cid not in hybrid_ids],
    }
