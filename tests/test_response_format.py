from cortex.response_format import compact_citation, format_answer_summary


def test_compact_citation_and_summary():
    cite = compact_citation({"id": "x", "source": "a.md", "score": 0.8, "section": "Intro", "text": "huge"})
    assert "text" not in cite
    assert cite["section"] == "Intro"
    summary = format_answer_summary({"mode": "extractive", "confidence": 0.7, "citations": [cite]})
    assert summary["citation_count"] == 1
