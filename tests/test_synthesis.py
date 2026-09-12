from cortex.synthesis import select_relevant_sentences


def test_select_relevant_sentences_prefers_question_matches():
    ev = [
        {
            "id": "11111111-1111-1111-1111-111111111111",
            "score": 0.6,
            "text": "Office hours are Monday to Friday. Refund requests require a valid order number. Snacks are free.",
        }
    ]
    out = select_relevant_sentences("How do I request a refund?", ev, max_sentences=1)
    assert "Refund requests require a valid order number." in out
    assert "[11111111-1111-1111-1111-111111111111]" in out
