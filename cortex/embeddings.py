"""Deterministic feature-hashing embeddings and vector math helpers."""
from __future__ import annotations

import hashlib
import math
from typing import Sequence

from .text import tokenize, ngrams

DIM = 256


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute cosine similarity between two equal-length vectors."""
    if len(a) != len(b):
        raise ValueError("Vector dimensions must match")
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def dot_product(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b):
        raise ValueError("Vector dimensions must match")
    return sum(x * y for x, y in zip(a, b))


def normalize_vector(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vector))
    return [x / norm for x in vector] if norm else vector


def embed_text(text: str, dim: int = DIM, include_bigrams: bool = False) -> list[float]:
    """Signed feature hashing baseline; deterministic and offline (not semantic embeddings)."""
    if dim < 16:
        raise ValueError("dim must be at least 16")
    vec = [0.0] * dim
    tokens = tokenize(text)
    features: list[tuple[str, float]] = [(tok, 1.0) for tok in tokens]
    if include_bigrams and len(tokens) >= 2:
        features.extend((bg, 0.5) for bg in ngrams(tokens, 2))
    for feat, weight in features:
        h = hashlib.sha256(feat.encode("utf-8")).digest()
        bucket = int.from_bytes(h[:4], "big") % dim
        vec[bucket] += weight if (h[4] & 1) else -weight
    return normalize_vector(vec)


def batch_embed(texts: Sequence[str], dim: int = DIM, include_bigrams: bool = False) -> list[list[float]]:
    """Embed a sequence of texts using the deterministic hashing vectorizer."""
    return [embed_text(t, dim=dim, include_bigrams=include_bigrams) for t in texts]
