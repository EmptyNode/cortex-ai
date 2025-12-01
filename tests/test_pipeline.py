from cortex.retrieval import LocalIndex, chunks, embed
from cortex.pipeline import build_graph

def test_chunk_overlap():
    result = list(chunks("doc", "one two three four five six", 3, 1))
    assert [c.text for c in result] == ["one two three", "three four five", "five six"]

def test_embeddings_are_deterministic():
    assert embed("Hello world") == embed("hello world")
    assert sum(x*x for x in embed("hello")) == 1

def test_grounded_retrieval():
    index = LocalIndex()
    index.add(chunks("policy", "Refund requests require an order number."))
    result = build_graph(index).invoke({"question": "refund order number"})
    assert result["mode"] == "extractive"
    assert result["citations"][0]["source"] == "policy"

def test_empty_index_abstains():
    assert build_graph(LocalIndex()).invoke({"question": "refund"})["mode"] == "abstain"

def test_invalid_model_citation_abstains():
    class Response:
        content = "An unsupported answer."
    class Model:
        def invoke(self, messages):
            return Response()
    index = LocalIndex()
    index.add(chunks("policy", "Refund requests require an order number."))
    result = build_graph(index, Model()).invoke({"question":"refund order"})
    assert result["mode"] == "abstain"
