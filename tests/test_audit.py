from cortex.audit import build_verification_audit

CID = "11111111-1111-1111-1111-111111111111"


def test_verification_audit_passes_grounded_answer():
    ev = [{"id": CID, "text": "Refund requests require an order number."}]
    report = build_verification_audit(f"Refund requests require an order number [{CID}].", ev)
    assert report["status"] == "pass"
    assert report["citation_coverage"] == 1.0


def test_verification_audit_flags_uncited_claim():
    ev = [{"id": CID, "text": "Refund requests require an order number."}]
    report = build_verification_audit("Refunds happen instantly with no receipt.", ev)
    assert report["status"] == "review"
    assert len(report["unsupported_sentences"]) == 1
