"""Local hybrid vector+BM25 retrieval and optional Qdrant persistence."""
from __future__ import annotations

import json
import math
from dataclasses import asdict
from pathlib import Path
from typing import Iterable

from .bm25 import BM25Index
from .chunking import chunk_words
from .embeddings import DIM, cosine_similarity, embed_text
from .models import Chunk
from .ranking import mmr_rerank, reciprocal_rank_fusion


def embed(text: str) -> list[float]:
    """Deterministic signed feature hashing; offline baseline, not semantic embeddings."""
    return embed_text(text, dim=DIM)


def chunks(source: str, text: str, size: int = 100, overlap: int = 20):
    """Backwards-compatible sliding word chunk generator."""
    yield from chunk_words(source, text, size=size, overlap=overlap)


class LocalIndex:
    def __init__(self) -> None:
        self.data: dict[str, tuple[Chunk, list[float]]] = {}
        self.bm25 = BM25Index()
        self.revision = 0

    def add(self, items: Iterable[Chunk]) -> int:
        count = 0
        for item in items:
            self.data[item.id] = (item, embed(item.text))
            self.bm25.add(item.id, item.text)
            count += 1
        if count:
            self.revision += 1
        return count

    def search(self, query: str, k: int = 4, min_score: float = 0.12) -> list[tuple[Chunk, float]]:
        q = embed(query)
        scores = [(sum(a * b for a, b in zip(q, v)), c) for c, v in self.data.values()]
        return [
            (c, s)
            for s, c in sorted(scores, key=lambda x: (-x[0], x[1].id))[:k]
            if s > min_score
        ]


class QdrantIndex:
    def __init__(self, url: str, collection: str = "cortex_chunks") -> None:
        from qdrant_client import QdrantClient, models
        self.client = QdrantClient(url=url)
        self.collection = collection
        self.revision = 0
        if not self.client.collection_exists(collection):
            self.client.create_collection(
                collection,
                vectors_config=models.VectorParams(size=DIM, distance=models.Distance.COSINE),
            )

    def add(self, items: Iterable[Chunk]) -> int:
        from qdrant_client import models
        points = [models.PointStruct(id=c.id, vector=embed(c.text), payload=asdict(c)) for c in items]
        if points:
            self.client.upsert(collection_name=self.collection, points=points, wait=True)
            self.revision += 1
        return len(points)

    def search(self, query: str, k: int = 4, min_score: float = 0.12) -> list[tuple[Chunk, float]]:
        result = self.client.query_points(
            collection_name=self.collection,
            query=embed(query),
            limit=k,
            score_threshold=min_score,
        )
        return [(Chunk.from_dict(p.payload), p.score) for p in result.points]
