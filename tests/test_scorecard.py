from cortex.scorecard import diff_eval_reports


def test_diff_eval_reports_detects_improvement_and_regression():
    base = {"recall_at_k": 0.7, "precision_at_k": 0.6, "mrr": 0.65, "hit_rate": 0.8, "abstain_accuracy": 1.0}
    better = {"recall_at_k": 0.9, "precision_at_k": 0.6, "mrr": 0.85, "hit_rate": 1.0, "abstain_accuracy": 1.0}
    worse = {"recall_at_k": 0.5, "precision_at_k": 0.6, "mrr": 0.65, "hit_rate": 0.8, "abstain_accuracy": 1.0}
    d_up = diff_eval_reports(base, better)
    assert d_up["ok"] is True and "mrr" in d_up["improved"]
    d_down = diff_eval_reports(base, worse)
    assert d_down["ok"] is False and "recall_at_k" in d_down["regressed"]
