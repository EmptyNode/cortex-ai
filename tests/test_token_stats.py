from cortex.token_stats import corpus_summary
from cortex.models import Chunk


def test_corpus_summary_handles_empty_and_populated():
    assert corpus_summary([])["chunks"] == 0
    summary = corpus_summary([
        Chunk(id="1", source="a", text="Refund policy rules apply."),
        Chunk(id="2", source="b", text="API key rotation happens every ninety days."),
    ])
    assert summary["chunks"] == 2
    assert summary["min_words"] == 4
    assert summary["max_words"] == 7
    assert summary["unique_tokens"] >= 6
