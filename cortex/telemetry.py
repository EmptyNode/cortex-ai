"""Lightweight in-memory latency percentile tracker."""
from __future__ import annotations

import math
import threading
from collections import deque


class LatencyTracker:
    def __init__(self, window: int = 500) -> None:
        self._samples: deque[float] = deque(maxlen=max(1, window))
        self._lock = threading.Lock()

    def record(self, duration_ms: float) -> None:
        if duration_ms < 0:
            return
        with self._lock:
            self._samples.append(float(duration_ms))

    def percentile(self, pct: float) -> float:
        with self._lock:
            if not self._samples:
                return 0.0
            ordered = sorted(self._samples)
        rank = max(0, min(len(ordered) - 1, math.ceil((pct / 100.0) * len(ordered)) - 1))
        return round(ordered[rank], 2)

    def summary(self) -> dict:
        with self._lock:
            count = len(self._samples)
            avg = round(sum(self._samples) / count, 2) if count else 0.0
        return {
            "count": count,
            "avg_ms": avg,
            "p50_ms": self.percentile(50),
            "p95_ms": self.percentile(95),
            "p99_ms": self.percentile(99),
        }
