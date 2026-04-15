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

    def list_sources(self) -> list[dict]:
        grouped: dict[str, dict] = {}
        for chunk, _ in self.data.values():
            entry = grouped.setdefault(chunk.source, {"source": chunk.source, "chunks": 0, "words": 0})
            entry["chunks"] += 1
            entry["words"] += len(chunk.text.split())
        return sorted(grouped.values(), key=lambda x: x["source"])

    def get_source_chunks(self, source: str) -> list[Chunk]:
        found = [chunk for chunk, _ in self.data.values() if chunk.source == source]
        return sorted(found, key=lambda c: (c.index, c.id))

    def delete_source(self, source: str) -> int:
        to_remove = [cid for cid, (chunk, _) in self.data.items() if chunk.source == source]
        for cid in to_remove:
            self.data.pop(cid, None)
            self.bm25.remove(cid)
        if to_remove:
            self.revision += 1
        return len(to_remove)

    def clear(self) -> None:
        self.data.clear()
        self.bm25.clear()
        self.revision += 1

    def stats(self) -> dict:
        sources = self.list_sources()
        return {
            "chunks": len(self.data),
            "sources": len(sources),
            "vocabulary": self.bm25.vocabulary_size,
            "revision": self.revision,
        }

    def search(
        self,
        query: str,
        k: int = 4,
        min_score: float = 0.12,
        sources: list[str] | None = None,
    ) -> list[tuple[Chunk, float]]:
        q = embed(query)
        source_filter = set(sources) if sources else None
        scores = []
        for c, v in self.data.values():
            if source_filter is not None and c.source not in source_filter:
                continue
            sim = cosine_similarity(q, v)
            if sim > min_score:
                scores.append((sim, c))
        scores.sort(key=lambda x: (-x[0], x[1].id))
        return [(c, s) for s, c in scores[:max(0, k)]]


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

    def search(
        self,
        query: str,
        k: int = 4,
        min_score: float = 0.12,
        sources: list[str] | None = None,
    ) -> list[tuple[Chunk, float]]:
        from qdrant_client import models
        qfilter = None
        if sources:
            qfilter = models.Filter(
                must=[models.FieldCondition(key="source", match=models.MatchAny(any=list(sources)))]
            )
        result = self.client.query_points(
            collection_name=self.collection,
            query=embed(query),
            limit=k,
            score_threshold=min_score,
            query_filter=qfilter,
        )
        return [(Chunk.from_dict(p.payload), p.score) for p in result.points]
