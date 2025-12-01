"""Local vector retrieval and optional Qdrant persistence."""
import hashlib
import math
import re
from dataclasses import dataclass, asdict
from uuid import uuid5, NAMESPACE_URL

DIM = 256

@dataclass(frozen=True)
class Chunk:
    id: str
    source: str
    text: str

def embed(text: str) -> list[float]:
    """Deterministic signed feature hashing; offline baseline, not semantic embeddings."""
    v = [0.0] * DIM
    for token in re.findall(r"\w+", text.casefold()):
        h = hashlib.sha256(token.encode()).digest()
        v[int.from_bytes(h[:4], "big") % DIM] += 1 if h[4] & 1 else -1
    norm = math.sqrt(sum(x*x for x in v))
    return [x/norm for x in v] if norm else v

def chunks(source: str, text: str, size: int = 100, overlap: int = 20):
    if not 0 <= overlap < size:
        raise ValueError("invalid chunk settings")
    words = text.split()
    for start in range(0, len(words), size-overlap):
        body = " ".join(words[start:start+size])
        yield Chunk(str(uuid5(NAMESPACE_URL, f"{source}:{start}:{body}")), source, body)
        if start+size >= len(words):
            break

class LocalIndex:
    def __init__(self):
        self.data = {}
        self.revision = 0

    def add(self, items):
        for item in items:
            self.data[item.id] = (item, embed(item.text))
        self.revision += 1

    def search(self, query, k=4):
        q = embed(query)
        scores = [(sum(a*b for a,b in zip(q,v)), c) for c,v in self.data.values()]
        return [(c, s) for s,c in sorted(scores, key=lambda x:(-x[0],x[1].id))[:k] if s > 0.12]

class QdrantIndex:
    def __init__(self, url, collection="cortex_chunks"):
        from qdrant_client import QdrantClient, models
        self.client = QdrantClient(url=url)
        self.collection = collection
        self.revision = 0
        if not self.client.collection_exists(collection):
            self.client.create_collection(collection, vectors_config=models.VectorParams(size=DIM, distance=models.Distance.COSINE))

    def add(self, items):
        from qdrant_client import models
        points = [models.PointStruct(id=c.id, vector=embed(c.text), payload=asdict(c)) for c in items]
        if points:
            self.client.upsert(collection_name=self.collection, points=points, wait=True)
            self.revision += 1

    def search(self, query, k=4):
        result = self.client.query_points(collection_name=self.collection, query=embed(query), limit=k, score_threshold=0.12)
        return [(Chunk(**p.payload), p.score) for p in result.points]
