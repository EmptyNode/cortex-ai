from cortex.cache_keys import build_query_cache_key


def test_cache_key_changes_with_options_and_revision():
    k1 = build_query_cache_key("ns", 1, {"question": "refund", "top_k": 4, "hybrid": True})
    k2 = build_query_cache_key("ns", 1, {"hybrid": True, "top_k": 4, "question": "refund"})
    k3 = build_query_cache_key("ns", 2, {"question": "refund", "top_k": 4, "hybrid": True})
    k4 = build_query_cache_key("ns", 1, {"question": "refund", "top_k": 6, "hybrid": True})
    assert k1 == k2
    assert k1 != k3
    assert k1 != k4
