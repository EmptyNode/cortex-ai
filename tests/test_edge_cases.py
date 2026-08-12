from fastapi.testclient import TestClient
from cortex.api import create_app
from cortex.retrieval import LocalIndex


def test_rejects_traversal_source_and_blank_inputs():
    client = TestClient(create_app(index=LocalIndex()))
    bad_src = client.post("/documents", json={"source": "../etc/passwd", "text": "hello"})
    assert bad_src.status_code == 400

    blank = client.post("/documents", json={"source": "ok.md", "text": "   "})
    assert blank.status_code == 422

    missing_export = client.get("/export/does-not-exist")
    assert missing_export.status_code == 404

    missing_fb = client.post("/history/does-not-exist/feedback", json={"rating": "up"})
    assert missing_fb.status_code == 404


def test_clear_cache_and_history_endpoints():
    client = TestClient(create_app(index=LocalIndex()))
    client.post("/demo/seed")
    client.post("/query", json={"question": "refund policy"})
    assert client.get("/history").json()
    assert client.post("/cache/clear").json()["cleared"] is True
    assert client.delete("/history").json()["cleared"] is True
    assert client.get("/history").json() == []
