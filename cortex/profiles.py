"""Named retrieval preset profiles for common local Q&A workflows."""
from __future__ import annotations

PROFILES: dict[str, dict] = {
    "strict": {"top_k": 3, "min_score": 0.22, "hybrid": True, "mmr": False},
    "balanced": {"top_k": 4, "min_score": 0.12, "hybrid": True, "mmr": False},
    "diverse": {"top_k": 6, "min_score": 0.08, "hybrid": True, "mmr": True},
    "lexical": {"top_k": 5, "min_score": 0.0, "hybrid": True, "mmr": False},
}


def get_profile(name: str) -> dict:
    key = name.strip().lower()
    if key not in PROFILES:
        raise ValueError(f"Unknown retrieval profile: {name}")
    return dict(PROFILES[key])
