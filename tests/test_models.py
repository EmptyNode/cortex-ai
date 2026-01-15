import pytest
from pydantic import ValidationError
from cortex.models import Chunk, DocumentInput, QueryInput


def test_chunk_roundtrip_dict():
    c = Chunk(id="id-1", source="doc.md", text="hello", section="Intro", index=2, metadata={"tag": "v1"})
    rebuilt = Chunk.from_dict(c.to_dict())
    assert rebuilt == c


def test_document_input_trims_and_rejects_blank():
    doc = DocumentInput(source="  guide.md  ", text="  some content  ")
    assert doc.source == "guide.md"
    assert doc.text == "some content"
    with pytest.raises(ValidationError):
        DocumentInput(source="   ", text="content")


def test_query_input_validates_bounds():
    q = QueryInput(question="  what is refund?  ", top_k=6, min_score=0.2)
    assert q.question == "what is refund?"
    with pytest.raises(ValidationError):
        QueryInput(question="ok", top_k=0)
