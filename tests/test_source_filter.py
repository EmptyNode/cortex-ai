from cortex.source_filter import parse_inline_source_filters


def test_parse_inline_source_filters():
    q, sources = parse_inline_source_filters("source:refund.md What is the window? source:faq.md")
    assert q == "What is the window?"
    assert sources == ["refund.md", "faq.md"]
