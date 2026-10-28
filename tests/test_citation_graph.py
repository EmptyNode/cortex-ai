from cortex.citation_graph import source_cooccurrence


def test_source_cooccurrence_counts_pairs():
    records = [
        {"citations": [{"source": "b.md"}, {"source": "a.md"}, {"source": "a.md"}]},
        {"citations": [{"source": "a.md"}, {"source": "b.md"}, {"source": "c.md"}]},
    ]
    out = source_cooccurrence(records)
    assert out["a.md <-> b.md"] == 2
    assert out["a.md <-> c.md"] == 1
