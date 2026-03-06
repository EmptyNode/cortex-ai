import pytest
from cortex.loaders import parse_frontmatter, parse_document_content


def test_parse_frontmatter_extracts_metadata():
    meta, body = parse_frontmatter("---\ntitle: Refunds\nowner: billing\n---\n\nPolicy text.")
    assert meta == {"title": "Refunds", "owner": "billing"}
    assert body == "Policy text."


def test_parse_json_jsonl_and_csv_content():
    jdocs = parse_document_content("faq.json", '[{"source": "faq1", "text": "Refund in 30 days", "category": "billing"}]')
    assert jdocs[0]["source"] == "faq1"
    assert jdocs[0]["metadata"]["category"] == "billing"

    jldocs = parse_document_content("notes.jsonl", '{"text": "Line one"}\n{"text": "Line two"}')
    assert len(jldocs) == 2

    cdocs = parse_document_content("items.csv", "title,policy\nRefund,30 days\nWarranty,1 year")
    assert len(cdocs) == 2
    assert "Warranty" in cdocs[1]["text"]


def test_rejects_unsupported_extension():
    with pytest.raises(ValueError, match="Unsupported"):
        parse_document_content("archive.zip", "binary")
