from cortex.text import (
    normalize_text,
    tokenize,
    split_sentences,
    split_paragraphs,
    parse_markdown_sections,
    extract_keywords,
    text_stats,
    ngrams,
    highlight_snippet,
)


def test_normalize_text_cleans_control_and_spaces():
    raw = "Hello\x07   world\r\n\r\n\r\nLine   two\t!"
    assert normalize_text(raw) == "Hello world\n\nLine two !"


def test_tokenize_with_stopwords():
    assert tokenize("The quick refund for the order", remove_stopwords=True) == ["quick", "refund", "order"]


def test_split_sentences_and_paragraphs():
    sample = "First sentence. Second sentence!\n\nNew paragraph here."
    assert split_sentences(sample) == ["First sentence.", "Second sentence!", "New paragraph here."]
    assert len(split_paragraphs(sample)) == 2


def test_parse_markdown_sections_preserves_breadcrumbs():
    md = "# Guide\nIntro text.\n## Billing\nRefund rules apply.\n## Auth\nSSO details."
    sections = parse_markdown_sections(md)
    assert sections == [
        ("Guide", "Intro text."),
        ("Guide > Billing", "Refund rules apply."),
        ("Guide > Auth", "SSO details."),
    ]


def test_keywords_stats_ngrams_and_snippet():
    text = "Refund policy covers refund requests within thirty days. Order numbers are required."
    assert extract_keywords(text, 3)[0] == "refund"
    stats = text_stats(text)
    assert stats["sentences"] == 2
    assert stats["words"] >= 10
    assert ngrams(["a", "b", "c"], 2) == ["a_b", "b_c"]
    snippet = highlight_snippet("Intro " * 40 + "refund policy details " + "tail " * 40, "refund", max_chars=80)
    assert "refund" in snippet.lower()
    assert snippet.startswith("...") and snippet.endswith("...")
