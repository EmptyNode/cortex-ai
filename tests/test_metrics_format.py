from cortex.metrics_format import format_prometheus_metrics


def test_format_prometheus_metrics():
    text = format_prometheus_metrics({
        "index": {"chunks": 12, "sources": 3},
        "cache": {"hits": 5, "misses": 2},
        "history": {"total_queries": 7},
    })
    assert "cortex_chunks_total 12" in text
    assert "cortex_sources_total 3" in text
    assert "cortex_cache_hits_total 5" in text
    assert "cortex_queries_total 7" in text
