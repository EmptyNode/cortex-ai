"""Lightweight in-memory BM25 lexical scorer for hybrid retrieval."""
from __future__ import annotations

import math
from collections import Counter

from .text import tokenize


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._docs: dict[str, Counter[str]] = {}
        self._doc_lens: dict[str, int] = {}
        self._df: Counter[str] = Counter()

    @property
    def size(self) -> int:
        return len(self._docs)

    @property
    def avg_doc_len(self) -> float:
        if not self._docs:
            return 0.0
        return sum(self._doc_lens.values()) / len(self._docs)

    @property
    def vocabulary_size(self) -> int:
        return len(self._df)

    def add(self, doc_id: str, text: str) -> None:
        if doc_id in self._docs:
            self.remove(doc_id)
        tokens = tokenize(text, remove_stopwords=True)
        counts = Counter(tokens)
        self._docs[doc_id] = counts
        self._doc_lens[doc_id] = len(tokens)
        for term in counts:
            self._df[term] += 1

    def remove(self, doc_id: str) -> bool:
        counts = self._docs.pop(doc_id, None)
        if counts is None:
            return False
        self._doc_lens.pop(doc_id, None)
        for term in counts:
            self._df[term] -= 1
            if self._df[term] <= 0:
                del self._df[term]
        return True

    def clear(self) -> None:
        self._docs.clear()
        self._doc_lens.clear()
        self._df.clear()

    def _idf(self, term: str) -> float:
        n = len(self._docs)
        df = self._df.get(term, 0)
        return math.log(1.0 + (n - df + 0.5) / (df + 0.5))

    def score(self, query: str, allowed_ids: set[str] | None = None) -> dict[str, float]:
        if not self._docs:
            return {}
        q_tokens = tokenize(query, remove_stopwords=True)
        if not q_tokens:
            return {}
        avgdl = self.avg_doc_len or 1.0
        scores: dict[str, float] = {}
        candidates = self._docs.keys() if allowed_ids is None else (i for i in allowed_ids if i in self._docs)
        for doc_id in candidates:
            tf_map = self._docs[doc_id]
            dl = self._doc_lens[doc_id]
            total = 0.0
            for term in q_tokens:
                tf = tf_map.get(term, 0)
                if tf == 0:
                    continue
                idf = self._idf(term)
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / avgdl))
                total += idf * (tf * (self.k1 + 1.0)) / denom
            if total > 0.0:
                scores[doc_id] = total
        return scores

    def search(self, query: str, k: int = 4, allowed_ids: set[str] | None = None) -> list[tuple[str, float]]:
        scores = self.score(query, allowed_ids=allowed_ids)
        return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:max(0, k)]

    def top_terms(self, limit: int = 10) -> list[tuple[str, int]]:
        return self._df.most_common(max(0, limit))
