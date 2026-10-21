"""Corpus-level vocabulary and document length distribution helpers."""
from __future__ import annotations

from typing import Iterable

from .models import Chunk
from .text import tokenize


def corpus_summary(chunks: Iterable[Chunk]) -> dict:
    items = list(chunks)
    if not items:
        return {"chunks": 0, "total_words": 0, "avg_words": 0.0, "min_words": 0, "max_words": 0, "unique_tokens": 0}
    lengths = [len(tokenize(c.text)) for c in items]
    vocab: set[str] = set()
    for c in items:
        vocab.update(tokenize(c.text, remove_stopwords=True))
    total = sum(lengths)
    return {
        "chunks": len(items),
        "total_words": total,
        "avg_words": round(total / len(items), 2),
        "min_words": min(lengths),
        "max_words": max(lengths),
        "unique_tokens": len(vocab),
    }
