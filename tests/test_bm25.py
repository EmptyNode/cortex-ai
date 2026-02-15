from cortex.bm25 import BM25Index


def test_bm25_ranks_relevant_document_first():
    idx = BM25Index()
    idx.add("d1", "Refund policy requires an order number within thirty days.")
    idx.add("d2", "Kubernetes pods autoscale based on CPU utilization.")
    idx.add("d3", "Refund approvals happen automatically for digital goods.")
    hits = idx.search("order number refund", k=2)
    assert hits[0][0] == "d1"
    assert idx.size == 3
    assert idx.vocabulary_size > 5


def test_bm25_remove_clear_and_allowed_filter():
    idx = BM25Index()
    idx.add("a", "alpha billing invoice")
    idx.add("b", "beta billing receipt")
    assert [doc_id for doc_id, _ in idx.search("billing", allowed_ids={"b"})] == ["b"]
    assert idx.remove("a") is True
    assert idx.remove("missing") is False
    idx.clear()
    assert idx.size == 0
    assert idx.search("billing") == []
