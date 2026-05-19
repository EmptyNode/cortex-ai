"""Retrieval and grounding evaluation harness for CortexAI."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class EvalCase:
    question: str
    expected_sources: list[str] = field(default_factory=list)
    expect_abstain: bool = False


def recall_at_k(retrieved_sources: list[str], expected_sources: list[str], k: int = 4) -> float:
    if not expected_sources:
        return 1.0
    top = set(retrieved_sources[:k])
    expected = set(expected_sources)
    return len(top & expected) / len(expected)


def precision_at_k(retrieved_sources: list[str], expected_sources: list[str], k: int = 4) -> float:
    top = retrieved_sources[:k]
    if not top:
        return 0.0
    expected = set(expected_sources)
    return sum(1 for s in top if s in expected) / len(top)


def reciprocal_rank(retrieved_sources: list[str], expected_sources: list[str]) -> float:
    expected = set(expected_sources)
    for rank, src in enumerate(retrieved_sources, start=1):
        if src in expected:
            return 1.0 / rank
    return 0.0


def evaluate_pipeline(graph: Any, cases: list[EvalCase], k: int = 4, hybrid: bool = True) -> dict:
    """Run an evaluation suite and compute retrieval, citation, and abstention metrics."""
    if not cases:
        return {"total": 0, "recall_at_k": 0.0, "precision_at_k": 0.0, "mrr": 0.0, "hit_rate": 0.0, "abstain_accuracy": 0.0, "cases": []}

    details: list[dict] = []
    recalls: list[float] = []
    precisions: list[float] = []
    mrrs: list[float] = []
    hits = 0
    abstain_correct = 0
    abstain_total = 0

    for case in cases:
        result = graph.invoke({"question": case.question, "top_k": k, "hybrid": hybrid})
        mode = result.get("mode", "abstain")
        citations = result.get("citations") or []
        cited_sources = [c.get("source", "") for c in citations]
        if case.expect_abstain:
            abstain_total += 1
            ok = mode == "abstain"
            if ok:
                abstain_correct += 1
            details.append({"question": case.question, "expect_abstain": True, "mode": mode, "passed": ok})
            continue

        r = recall_at_k(cited_sources, case.expected_sources, k=k)
        p = precision_at_k(cited_sources, case.expected_sources, k=k)
        rr = reciprocal_rank(cited_sources, case.expected_sources)
        recalls.append(r)
        precisions.append(p)
        mrrs.append(rr)
        hit = rr > 0.0
        if hit:
            hits += 1
        details.append({
            "question": case.question,
            "expected_sources": case.expected_sources,
            "cited_sources": cited_sources,
            "mode": mode,
            "recall_at_k": round(r, 4),
            "precision_at_k": round(p, 4),
            "mrr": round(rr, 4),
            "passed": hit and mode != "abstain",
        })

    non_abstain = len(recalls)
    return {
        "total": len(cases),
        "answerable_cases": non_abstain,
        "abstain_cases": abstain_total,
        "recall_at_k": round(sum(recalls) / non_abstain, 4) if non_abstain else 0.0,
        "precision_at_k": round(sum(precisions) / non_abstain, 4) if non_abstain else 0.0,
        "mrr": round(sum(mrrs) / non_abstain, 4) if non_abstain else 0.0,
        "hit_rate": round(hits / non_abstain, 4) if non_abstain else 0.0,
        "abstain_accuracy": round(abstain_correct / abstain_total, 4) if abstain_total else 1.0,
        "cases": details,
    }


def format_eval_markdown(report: dict) -> str:
    lines = [
        "# CortexAI Evaluation Report",
        "",
        f"- **Total cases:** {report.get('total', 0)}",
        f"- **Recall@K:** {report.get('recall_at_k', 0.0)}",
        f"- **Precision@K:** {report.get('precision_at_k', 0.0)}",
        f"- **MRR:** {report.get('mrr', 0.0)}",
        f"- **Hit Rate:** {report.get('hit_rate', 0.0)}",
        f"- **Abstain Accuracy:** {report.get('abstain_accuracy', 0.0)}",
        "",
        "| Question | Mode | Passed |",
        "| :--- | :--- | :--- |",
    ]
    for case in report.get("cases", []):
        lines.append(f"| {case['question']} | `{case['mode']}` | {'yes' if case['passed'] else 'no'} |")
    return "\n".join(lines)
