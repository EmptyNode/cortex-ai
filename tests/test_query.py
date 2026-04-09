from cortex.query import rewrite_query, suggest_followups


def test_rewrite_query_expands_contractions_and_synonyms():
    out = rewrite_query("What's the refund policy?")
    assert "what is" in out["normalized"].lower()
    assert "return" in out["added_terms"]
    assert "refund" in out["keywords"]


def test_suggest_followups_avoids_existing_query_terms():
    ev = [{"text": "Refund eligibility depends on order receipt verification and warranty window."}]
    suggestions = suggest_followups("refund", ev, limit=2)
    assert len(suggestions) == 2
    assert all("refund" not in s.lower() for s in suggestions)
