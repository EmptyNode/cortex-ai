from cortex.context_budget import estimate_tokens, fit_evidence_budget


def test_fit_evidence_budget_truncates_gracefully():
    ev = [
        {"id": "1", "text": "word " * 20},
        {"id": "2", "text": "word " * 20},
        {"id": "3", "text": "word " * 20},
    ]
    assert estimate_tokens("one two three") >= 3
    kept, truncated = fit_evidence_budget(ev, max_tokens=55)
    assert len(kept) == 2
    assert truncated is True
