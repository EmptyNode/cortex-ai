from cortex.telemetry import LatencyTracker


def test_latency_tracker_percentiles():
    tracker = LatencyTracker(window=10)
    assert tracker.summary()["count"] == 0
    for val in [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]:
        tracker.record(val)
    summary = tracker.summary()
    assert summary["count"] == 10
    assert summary["p50_ms"] == 50.0
    assert summary["p95_ms"] == 100.0
    assert summary["avg_ms"] == 55.0
