import time
from cortex.cache import MemoryCache


def test_memory_cache_hit_miss_and_eviction():
    cache = MemoryCache(max_entries=2, ttl_seconds=10)
    assert cache.get("a") is None
    cache.set("a", {"v": 1})
    cache.set("b", {"v": 2})
    assert cache.get("a") == {"v": 1}
    cache.set("c", {"v": 3})  # evicts LRU "b"
    assert cache.get("b") is None
    assert cache.get("c") == {"v": 3}
    st = cache.stats()
    assert st["evictions"] == 1
    assert st["hits"] == 2


def test_memory_cache_ttl_expiration():
    cache = MemoryCache(max_entries=4, ttl_seconds=1)
    cache.set("temp", {"ok": True}, ttl_seconds=1)
    assert cache.get("temp") == {"ok": True}
    time.sleep(1.05)
    assert cache.get("temp") is None
    cache.clear()
    assert cache.stats()["entries"] == 0
