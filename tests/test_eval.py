from cortex.eval import EvalCase, recall_at_k, precision_at_k, reciprocal_rank, evaluate_pipeline, format_eval_markdown
from cortex.retrieval import LocalIndex, chunks
from cortex.pipeline import build_graph


def test_eval_metrics_and_runner():
    assert recall_at_k(["a", "b"], ["a", "c"], k=2) == 0.5
    assert precision_at_k(["a", "b"], ["a", "c"], k=2) == 0.5
    assert reciprocal_rank(["x", "a"], ["a"]) == 0.5

    idx = LocalIndex()
    idx.add(chunks("refunds.md", "Refund requests require an order number."))
    idx.add(chunks("deploy.md", "Deployments use blue green rollouts."))
    graph = build_graph(idx)
    cases = [
        EvalCase(question="refund order number", expected_sources=["refunds.md"]),
        EvalCase(question="quantum entanglement banana", expect_abstain=True),
    ]
    report = evaluate_pipeline(graph, cases, k=2, hybrid=True)
    assert report["total"] == 2
    assert report["hit_rate"] == 1.0
    assert report["abstain_accuracy"] == 1.0
    md = format_eval_markdown(report)
    assert "# CortexAI Evaluation Report" in md
