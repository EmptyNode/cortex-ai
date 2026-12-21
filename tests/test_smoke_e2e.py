from fastapi.testclient import TestClient
from cortex.api import create_app
from cortex.retrieval import LocalIndex


def test_end_to_end_playground_workflow():
    client = TestClient(create_app(index=LocalIndex()))
    assert client.post("/demo/seed").status_code == 200
    ans = client.post("/query", json={
        "question": "How often should API keys be rotated?",
        "hybrid": True,
        "mmr": True,
        "trace": True,
    }).json()
    assert ans["mode"] == "extractive"
    assert ans["confidence"] > 0.4
    assert ans["citations"][0]["source"] == "security-guide.md"
    assert len(ans["trace"]) == 4

    eval_res = client.post("/eval/synthetic").json()
    assert eval_res["hit_rate"] == 1.0
    assert eval_res["abstain_accuracy"] == 1.0
