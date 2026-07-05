"""Bounded in-memory query history and reviewer feedback store."""
from __future__ import annotations

import threading
from collections import deque
from datetime import datetime, timezone
from uuid import uuid4


class QueryHistory:
    def __init__(self, max_entries: int = 200) -> None:
        self._entries: deque[dict] = deque(maxlen=max(1, max_entries))
        self._lock = threading.Lock()

    def record(
        self,
        question: str,
        answer: str,
        mode: str,
        citation_count: int,
        latency_ms: float,
        cached: bool = False,
        confidence: float = 0.0,
        abstain_reason: str | None = None,
        citations: list[dict] | None = None,
    ) -> dict:
        entry = {
            "id": str(uuid4()),
            "question": question,
            "answer": answer,
            "mode": mode,
            "citation_count": citation_count,
            "citations": list(citations or []),
            "latency_ms": round(latency_ms, 2),
            "cached": cached,
            "confidence": confidence,
            "abstain_reason": abstain_reason,
            "feedback": None,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        with self._lock:
            self._entries.appendleft(entry)
        return dict(entry)

    def get(self, query_id: str) -> dict | None:
        with self._lock:
            for entry in self._entries:
                if entry["id"] == query_id:
                    return dict(entry)
        return None

    def list_recent(self, limit: int = 50) -> list[dict]:
        with self._lock:
            return [dict(e) for e in list(self._entries)[:max(0, limit)]]

    def set_feedback(self, query_id: str, rating: str, comment: str | None = None) -> dict | None:
        if rating not in {"up", "down"}:
            raise ValueError("rating must be 'up' or 'down'")
        with self._lock:
            for entry in self._entries:
                if entry["id"] == query_id:
                    entry["feedback"] = {
                        "rating": rating,
                        "comment": (comment or "").strip() or None,
                        "at": datetime.now(timezone.utc).isoformat(),
                    }
                    return dict(entry)
        return None

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    def stats(self) -> dict:
        with self._lock:
            items = list(self._entries)
        total = len(items)
        by_mode: dict[str, int] = {}
        up = down = cached = 0
        latency_sum = 0.0
        for e in items:
            by_mode[e["mode"]] = by_mode.get(e["mode"], 0) + 1
            latency_sum += float(e["latency_ms"])
            if e["cached"]:
                cached += 1
            fb = e.get("feedback")
            if fb:
                if fb["rating"] == "up":
                    up += 1
                elif fb["rating"] == "down":
                    down += 1
        return {
            "total_queries": total,
            "by_mode": by_mode,
            "cached_queries": cached,
            "avg_latency_ms": round(latency_sum / total, 2) if total else 0.0,
            "feedback_up": up,
            "feedback_down": down,
        }
