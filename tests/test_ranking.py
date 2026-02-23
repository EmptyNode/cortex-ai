import pytest
from cortex.ranking import reciprocal_rank_fusion, min_max_normalize, mmr_rerank


def test_rrf_fuses_dense_and_lexical_lists():
    dense = [("a", 0.9), ("b", 0.7), ("c", 0.4)]
    lexical = [("b", 5.0), ("d", 3.0), ("a", 1.0)]
    fused = reciprocal_rank_fusion([dense, lexical])
    top_ids = [doc_id for doc_id, _ in fused[:2]]
    assert set(top_ids) == {"a", "b"}


def test_mmr_prefers_diversity_over_duplicate_vector():
    candidates = [
        ("dup1", 0.95, [1.0, 0.0]),
        ("dup2", 0.94, [1.0, 0.0]),
        ("diverse", 0.80, [0.0, 1.0]),
    ]
    picked = mmr_rerank(candidates, k=2, lambda_mult=0.5)
    assert [p[0] for p in picked] == ["dup1", "diverse"]


def test_min_max_normalize_handles_equal_scores():
    assert min_max_normalize({"a": 2.0, "b": 2.0}) == {"a": 1.0, "b": 1.0}
    norm = min_max_normalize({"a": 1.0, "b": 3.0})
    assert norm["a"] == pytest.approx(0.0)
    assert norm["b"] == pytest.approx(1.0)
