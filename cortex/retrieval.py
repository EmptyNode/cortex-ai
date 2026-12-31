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

    def export_snapshot(self) -> dict:
        return {
            "version": 1,
            "revision": self.revision,
            "chunks": [chunk.to_dict() for chunk, _ in self.data.values()],
        }

    def load_snapshot(self, snapshot: dict, replace: bool = True) -> int:
        if snapshot.get("version") != 1 or not isinstance(snapshot.get("chunks"), list):
            raise ValueError("Invalid snapshot format")
        if replace:
            self.data.clear()
            self.bm25.clear()
        items = [Chunk.from_dict(raw) for raw in snapshot["chunks"]]
        return self.add(items)

    def save_snapshot_file(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.export_snapshot(), indent=2), encoding="utf-8")

    def load_snapshot_file(self, path: str | Path, replace: bool = True) -> int:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return self.load_snapshot(data, replace=replace)

    def stats(self) -> dict:
        sources = self.list_sources()
        return {
            "chunks": len(self.data),
            "sources": len(sources),
            "vocabulary": self.bm25.vocabulary_size,
            "revision": self.revision,
        }

    def _filtered_ids(self, sources: list[str] | None) -> set[str]:
        if not sources:
            return set(self.data.keys())
        source_set = set(sources)
        return {cid for cid, (chunk, _) in self.data.items() if chunk.source in source_set}

    def search(
        self,
        query: str,
        k: int = 4,
        min_score: float = 0.12,
        sources: list[str] | None = None,
        hybrid: bool = False,
        mmr: bool = False,
        alpha: float = 0.5,
    ) -> list[tuple[Chunk, float]]:
        if k <= 0 or not self.data:
            return []
        allowed = self._filtered_ids(sources)
        if not allowed:
            return []
        q = embed(query)
        dense_all = [
            (cid, cosine_similarity(q, self.data[cid][1]))
            for cid in allowed
        ]
        dense_ranked = sorted(
            [(cid, s) for cid, s in dense_all if s > min_score],
            key=lambda x: (-x[1], x[0]),
        )
        dense_map = dict(dense_all)

        if hybrid:
            lexical_ranked = self.bm25.search(query, k=max(k * 3, 12), allowed_ids=allowed)
            fused = reciprocal_rank_fusion(
                [dense_ranked[:max(k * 3, 12)], lexical_ranked],
                weights=[alpha, 1.0 - alpha],
            )
            ordered_ids: list[tuple[str, float]] = []
            max_rrf = fused[0][1] if fused else 1.0
            for cid, rrf in fused:
                # Report bounded [0, 1] blended score preserving ordering
                norm_score = round(min(1.0, max(dense_map.get(cid, 0.0), rrf / max_rrf)), 4)
                ordered_ids.append((cid, norm_score))
        else:
            ordered_ids = [(cid, round(s, 4)) for cid, s in dense_ranked]

        if mmr and len(ordered_ids) > 1:
            pool = [(cid, score, self.data[cid][1]) for cid, score in ordered_ids[:max(k * 3, 12)]]
            ordered_ids = mmr_rerank(pool, k=k, lambda_mult=0.7)
        else:
            ordered_ids = ordered_ids[:k]

        return [(self.data[cid][0], float(score)) for cid, score in ordered_ids]


    def upsert_document(self, source: str, items: Iterable[Chunk]) -> int:
        self.delete_source(source)
        return self.add(items)


class QdrantIndex:
    def __init__(self, url: str, collection: str = "cortex_chunks", api_key: str | None = None) -> None:
        from qdrant_client import QdrantClient, models
        self.client = QdrantClient(url=url, api_key=api_key)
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

    def list_sources(self) -> list[dict]:
        grouped: dict[str, dict] = {}
        offset = None
        while True:
            points, offset = self.client.scroll(
                collection_name=self.collection,
                limit=250,
                offset=offset,
                with_payload=["source", "text"],
                with_vectors=False,
            )
            for p in points:
                payload = p.payload or {}
                src = str(payload.get("source", ""))
                if not src:
                    continue
                entry = grouped.setdefault(src, {"source": src, "chunks": 0, "words": 0})
                entry["chunks"] += 1
                entry["words"] += len(str(payload.get("text", "")).split())
            if offset is None:
                break
        return sorted(grouped.values(), key=lambda x: x["source"])

    def get_source_chunks(self, source: str) -> list[Chunk]:
        from qdrant_client import models
        found: list[Chunk] = []
        offset = None
        qfilter = models.Filter(
            must=[models.FieldCondition(key="source", match=models.MatchValue(value=source))]
        )
        while True:
            points, offset = self.client.scroll(
                collection_name=self.collection,
                scroll_filter=qfilter,
                limit=250,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for p in points:
                if p.payload:
                    found.append(Chunk.from_dict(p.payload))
            if offset is None:
                break
        return sorted(found, key=lambda c: (c.index, c.id))

    def search(
        self,
        query: str,
        k: int = 4,
        min_score: float = 0.12,
        sources: list[str] | None = None,
        hybrid: bool = False,
        mmr: bool = False,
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

    def delete_source(self, source: str) -> int:
        from qdrant_client import models
        existing = self.get_source_chunks(source)
        if not existing:
            return 0
        self.client.delete(
            collection_name=self.collection,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[models.FieldCondition(key="source", match=models.MatchValue(value=source))]
                )
            ),
            wait=True,
        )
        self.revision += 1
        return len(existing)

    def clear(self) -> None:
        from qdrant_client import models
        self.client.delete_collection(collection_name=self.collection)
        self.client.create_collection(
            self.collection,
            vectors_config=models.VectorParams(size=DIM, distance=models.Distance.COSINE),
        )
        self.revision += 1

    def stats(self) -> dict:
        info = self.client.get_collection(self.collection)
        return {
            "chunks": int(getattr(info, "points_count", 0) or 0),
            "sources": len(self.list_sources()),
            "collection": self.collection,
            "revision": self.revision,
        }
