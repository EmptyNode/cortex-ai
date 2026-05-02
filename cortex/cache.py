"""Thread-safe in-memory LRU+TTL cache and optional Redis adapter."""
from __future__ import annotations

import json
import threading
import time
from collections import OrderedDict
from typing import Any


class MemoryCache:
    def __init__(self, max_entries: int = 256, ttl_seconds: int = 300) -> None:
        self.max_entries = max(1, max_entries)
        self.ttl_seconds = max(1, ttl_seconds)
        self._items: OrderedDict[str, tuple[float, str]] = OrderedDict()
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def get(self, key: str) -> Any | None:
        now = time.monotonic()
        with self._lock:
            entry = self._items.get(key)
            if entry is None:
                self.misses += 1
                return None
            expires_at, raw = entry
            if now >= expires_at:
                del self._items[key]
                self.misses += 1
                return None
            self._items.move_to_end(key)
            self.hits += 1
            return json.loads(raw)

    def set(self, key: str, value: Any, ttl_seconds: int | None = None) -> None:
        ttl = self.ttl_seconds if ttl_seconds is None else max(1, ttl_seconds)
        expires_at = time.monotonic() + ttl
        payload = json.dumps(value)
        with self._lock:
            if key in self._items:
                self._items.move_to_end(key)
            self._items[key] = (expires_at, payload)
            while len(self._items) > self.max_entries:
                self._items.popitem(last=False)
                self.evictions += 1

    def clear(self) -> None:
        with self._lock:
            self._items.clear()

    def stats(self) -> dict:
        with self._lock:
            total = self.hits + self.misses
            return {
                "mode": "memory",
                "entries": len(self._items),
                "max_entries": self.max_entries,
                "hits": self.hits,
                "misses": self.misses,
                "evictions": self.evictions,
                "hit_rate": round(self.hits / total, 4) if total else 0.0,
            }


class RedisCache:
    def __init__(self, url: str, ttl_seconds: int = 300) -> None:
        from redis import Redis
        self.client = Redis.from_url(url, decode_responses=True)
        self.ttl_seconds = max(1, ttl_seconds)
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> Any | None:
        try:
            raw = self.client.get(key)
        except Exception:
            self.misses += 1
            return None
        if not raw:
            self.misses += 1
            return None
        self.hits += 1
        return json.loads(raw)

    def set(self, key: str, value: Any, ttl_seconds: int | None = None) -> None:
        ttl = self.ttl_seconds if ttl_seconds is None else max(1, ttl_seconds)
        try:
            self.client.setex(key, ttl, json.dumps(value))
        except Exception:
            pass

    def clear(self) -> None:
        try:
            for key in self.client.scan_iter(match="cortex:*"):
                self.client.delete(key)
        except Exception:
            pass

    def stats(self) -> dict:
        total = self.hits + self.misses
        return {
            "mode": "redis",
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": round(self.hits / total, 4) if total else 0.0,
        }
