from cortex.benchmarks import SYNTHETIC_DOCUMENTS, SYNTHETIC_EVAL_CASES
from cortex.chunking import chunk_document
from cortex.retrieval import LocalIndex
from cortex.pipeline import build_graph
from cortex.eval import evaluate_pipeline


def test_synthetic_benchmark_achieves_perfect_grounding():
    idx = LocalIndex()
    for doc in SYNTHETIC_DOCUMENTS:
        idx.add(chunk_document(doc["source"], doc["text"], strategy="markdown"))
    graph = build_graph(idx)
    report = evaluate_pipeline(graph, list(SYNTHETIC_EVAL_CASES), k=3, hybrid=True)
    assert report["hit_rate"] == 1.0
    assert report["abstain_accuracy"] == 1.0
    assert report["mrr"] >= 0.9
