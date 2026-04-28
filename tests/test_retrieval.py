import pytest
from cortex.retrieval import LocalIndex, chunks


def test_local_index_source_lifecycle_and_filter():
    idx = LocalIndex()
    idx.add(chunks("alpha", "Refund requests require an order number."))
    idx.add(chunks("beta", "Billing invoices are sent monthly to admins."))
    assert idx.stats()["sources"] == 2
    assert len(idx.get_source_chunks("alpha")) == 1
    assert [s["source"] for s in idx.list_sources()] == ["alpha", "beta"]

    filtered = idx.search("refund", sources=["beta"])
    assert filtered == []

    assert idx.delete_source("alpha") == 1
    assert idx.stats()["sources"] == 1
    idx.clear()
    assert idx.stats()["chunks"] == 0


def test_local_index_hybrid_and_mmr():
    idx = LocalIndex()
    idx.add(chunks("doc1", "Refund policy requires order number receipt verification."))
    idx.add(chunks("doc2", "Refund policy requires order number receipt verification."))
    idx.add(chunks("doc3", "Warranty claims cover hardware defects for twelve months."))
    hybrid = idx.search("order number", k=2, hybrid=True)
    assert len(hybrid) >= 1
    assert hybrid[0][0].source in {"doc1", "doc2"}
    mmr = idx.search("refund warranty", k=2, hybrid=True, mmr=True)
    assert len(mmr) == 2


def test_local_index_snapshot_roundtrip(tmp_path):
    idx = LocalIndex()
    idx.add(chunks("guide.md", "Rotate API tokens every ninety days."))
    snap_path = tmp_path / "index.snapshot.json"
    idx.save_snapshot_file(snap_path)

    restored = LocalIndex()
    count = restored.load_snapshot_file(snap_path)
    assert count == 1
    hits = restored.search("API tokens", hybrid=True)
    assert hits[0][0].source == "guide.md"

    with pytest.raises(ValueError, match="Invalid snapshot"):
        restored.load_snapshot({"version": 99})
