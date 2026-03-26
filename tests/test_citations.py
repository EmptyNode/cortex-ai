from cortex.citations import (
    extract_citation_ids,
    strip_citations,
    validate_citations,
    sentence_citation_coverage,
    lexical_grounding_score,
    find_unsupported_sentences,
    compute_confidence,
    format_numbered_citations,
)

ID_A = "11111111-1111-1111-1111-111111111111"
ID_B = "22222222-2222-2222-2222-222222222222"


def test_extract_and_validate_citations():
    answer = f"Refunds require order numbers [{ID_A}]. Repeat [{ID_A}]."
    assert extract_citation_ids(answer) == [ID_A]
    assert strip_citations(answer) == "Refunds require order numbers . Repeat ."
    res = validate_citations(answer, [{"id": ID_A, "source": "policy", "text": "Refunds require order numbers."}])
    assert res["valid"] is True
    assert len(res["citations"]) == 1
    bad = validate_citations(f"Claim [{ID_B}]", [{"id": ID_A, "text": "other"}])
    assert bad["valid"] is False
    assert bad["unknown_ids"] == [ID_B]


def test_coverage_grounding_and_unsupported():
    ev = [{"id": ID_A, "source": "policy", "text": "Refund requests require an order number.", "score": 0.8}]
    ans = f"Refund requests require an order number [{ID_A}]. Uncited extra sentence."
    cov = sentence_citation_coverage(ans)
    assert 0.4 <= cov <= 0.6
    grounding = lexical_grounding_score(f"Refund requests require order number [{ID_A}]", ev)
    assert grounding["score"] == 1.0
    flagged = find_unsupported_sentences(ans, ev)
    assert len(flagged) == 1
    assert compute_confidence(ev, grounding["score"], 1.0) > 0.7


def test_format_numbered_citations():
    out, footnotes = format_numbered_citations(f"Fact one [{ID_A}].", [{"id": ID_A, "source": "policy.md"}])
    assert out == "Fact one [1]."
    assert footnotes[0]["number"] == 1
    assert footnotes[0]["source"] == "policy.md"
