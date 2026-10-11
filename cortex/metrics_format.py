"""Prometheus-style text metric exposition formatter for local monitoring."""
from __future__ import annotations


def format_prometheus_metrics(stats: dict) -> str:
    idx = stats.get("index") or {}
    cache = stats.get("cache") or {}
    hist = stats.get("history") or {}
    lines = [
        "# HELP cortex_chunks_total Total indexed chunks.",
        "# TYPE cortex_chunks_total gauge",
        f"cortex_chunks_total {int(idx.get('chunks', 0))}",
        "# HELP cortex_sources_total Total indexed document sources.",
        "# TYPE cortex_sources_total gauge",
        f"cortex_sources_total {int(idx.get('sources', 0))}",
        "# HELP cortex_cache_hits_total Cache hit count.",
        "# TYPE cortex_cache_hits_total counter",
        f"cortex_cache_hits_total {int(cache.get('hits', 0))}",
        "# HELP cortex_cache_misses_total Cache miss count.",
        "# TYPE cortex_cache_misses_total counter",
        f"cortex_cache_misses_total {int(cache.get('misses', 0))}",
        "# HELP cortex_queries_total Recorded query count.",
        "# TYPE cortex_queries_total counter",
        f"cortex_queries_total {int(hist.get('total_queries', 0))}",
    ]
    return "\n".join(lines) + "\n"
