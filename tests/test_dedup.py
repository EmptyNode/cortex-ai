from cortex.dedup import deduplicate_chunks, content_fingerprint
from cortex.models import Chunk


def test_deduplicate_chunks_drops_normalized_duplicates():
    a = Chunk(id="1", source="a", text="Refund policy   applies.")
    b = Chunk(id="2", source="b", text="refund policy applies.")
    c = Chunk(id="3", source="c", text="Warranty lasts one year.")
    assert content_fingerprint(a.text) == content_fingerprint(b.text)
    unique, dropped = deduplicate_chunks([a, b, c])
    assert len(unique) == 2
    assert dropped == 1
