from cortex.snippet_format import highlight_terms_markdown, highlight_terms_html


def test_highlights_terms_and_escapes_html():
    assert "**refund**" in highlight_terms_markdown("A refund requires a receipt.", "refund").lower()
    safe = highlight_terms_html("<script>alert(1)</script> refund policy", "refund")
    assert "<script>" not in safe
    assert "<mark>refund</mark>" in safe
