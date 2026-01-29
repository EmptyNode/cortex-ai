import pytest
from cortex.chunking import chunk_words, chunk_sentences, chunk_paragraphs, chunk_markdown, chunk_document


def test_chunk_words_validates_overlap():
    with pytest.raises(ValueError, match="invalid chunk settings"):
        list(chunk_words("s", "one two three", size=3, overlap=3))


def test_chunk_sentences_respects_word_budget():
    text = "One two three four five. Six seven eight nine ten. Eleven twelve thirteen fourteen fifteen."
    out = list(chunk_sentences("doc", text, max_words=10, overlap_sentences=0))
    assert len(out) == 2
    assert out[0].text.startswith("One two")
    assert out[1].text.startswith("Eleven twelve")


def test_chunk_paragraphs_groups_short_paragraphs():
    text = "Short para one.\n\nShort para two.\n\nShort para three."
    out = list(chunk_paragraphs("doc", text, max_words=50))
    assert len(out) == 1
    assert "Short para three." in out[0].text


def test_chunk_markdown_attaches_section_breadcrumbs():
    md = "# Policy\n## Returns\nItems may be returned within 30 days.\n## Shipping\nFree over $50."
    out = list(chunk_markdown("policy.md", md, max_words=50))
    assert [c.section for c in out] == ["Policy > Returns", "Policy > Shipping"]


def test_chunk_document_rejects_unknown_strategy():
    with pytest.raises(ValueError, match="Unknown chunking strategy"):
        chunk_document("doc", "hello world", strategy="invalid")
