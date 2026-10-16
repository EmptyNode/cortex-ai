"""Compute compact health scorecards comparing evaluation reports."""
from __future__ import annotations


def diff_eval_reports(baseline: dict, candidate: dict) -> dict:
    keys = ("recall_at_k", "precision_at_k", "mrr", "hit_rate", "abstain_accuracy")
    deltas = {}
    for key in keys:
        b = float(baseline.get(key, 0.0))
        c = float(candidate.get(key, 0.0))
        deltas[key] = round(c - b, 4)
    regressed = [k for k, v in deltas.items() if v < 0]
    improved = [k for k, v in deltas.items() if v > 0]
    return {"deltas": deltas, "improved": improved, "regressed": regressed, "ok": not regressed}
