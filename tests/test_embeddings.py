import pytest
from cortex.embeddings import embed_text, batch_embed, cosine_similarity, dot_product


def test_embed_text_normalizes_and_supports_bigrams():
    v1 = embed_text("Refund policy update")
    v2 = embed_text("refund policy update")
    assert v1 == v2
    assert dot_product(v1, v1) == pytest.approx(1.0)
    vb = embed_text("Refund policy update", include_bigrams=True)
    assert vb != v1
    assert cosine_similarity(v1, v1) == pytest.approx(1.0)


def test_batch_embed_and_validation():
    vectors = batch_embed(["alpha", "beta"], dim=64)
    assert len(vectors) == 2 and len(vectors[0]) == 64
    with pytest.raises(ValueError):
        cosine_similarity([1.0], [1.0, 2.0])
    with pytest.raises(ValueError):
        embed_text("hi", dim=4)
