import json
from cortex.exporter import export_json, export_markdown, export_plaintext_citations

CID = "11111111-1111-1111-1111-111111111111"


def test_exporters_format_grounded_answer():
    rec = {
        "question": "What is the refund rule?",
        "answer": f"Refunds need an order number [{CID}].",
        "mode": "extractive",
        "confidence": 0.85,
        "citations": [{"id": CID, "source": "policy.md", "section": "Billing"}],
    }
    parsed = json.loads(export_json(rec))
    assert parsed["schema_version"] == 1
    assert parsed["result"]["mode"] == "extractive"

    md = export_markdown(rec)
    assert "Refunds need an order number [1]." in md
    assert "policy.md" in md
    assert "Billing" in md

    plain = export_plaintext_citations(rec["citations"])
    assert "[1] policy.md (Billing)" in plain
