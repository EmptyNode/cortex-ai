import pytest
from cortex.history import QueryHistory


def test_history_records_feedback_and_aggregates():
    hist = QueryHistory(max_entries=3)
    first = hist.record("Q1", "A1", "extractive", 1, 12.5, cached=False, confidence=0.8)
    hist.record("Q2", "Insufficient evidence.", "abstain", 0, 4.0, cached=True, abstain_reason="no_evidence")
    updated = hist.set_feedback(first["id"], "up", "Helpful citation")
    assert updated["feedback"]["rating"] == "up"
    assert hist.get(first["id"])["feedback"]["comment"] == "Helpful citation"

    st = hist.stats()
    assert st["total_queries"] == 2
    assert st["by_mode"]["extractive"] == 1
    assert st["by_mode"]["abstain"] == 1
    assert st["feedback_up"] == 1
    assert st["cached_queries"] == 1

    with pytest.raises(ValueError):
        hist.set_feedback(first["id"], "invalid")
    hist.clear()
    assert hist.list_recent() == []
