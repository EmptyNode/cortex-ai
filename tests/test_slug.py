from cortex.slug import slugify


def test_slugify_produces_safe_labels():
    assert slugify("Q4 Refund Policy (Draft)!") == "q4-refund-policy-draft"
    assert slugify("   ") == "document"
    assert len(slugify("a" * 100, max_len=20)) == 20
