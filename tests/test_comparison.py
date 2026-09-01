from cortex.comparison import compare_retrieval_modes
from cortex.retrieval import LocalIndex, chunks


def test_compare_retrieval_modes_reports_overlap():
    idx = LocalIndex()
    idx.add(chunks("policy", "Refund requests require an order number."))
    idx.add(chunks("billing", "Monthly billing invoices are emailed automatically."))
    diff = compare_retrieval_modes(idx, "order number", k=2)
    assert diff["overlap_count"] >= 1
    assert isinstance(diff["hybrid_only"], list)
