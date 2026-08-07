from fastapi.testclient import TestClient
from cortex.api import create_app
from cortex.retrieval import LocalIndex


def make_client(**kwargs):
    app = create_app(index=LocalIndex(), **kwargs)
    return TestClient(app)


def test_health_stats_and_security_headers():
    client = make_client()
    r = client.get("/health")
    assert r.status_code == 200
    assert r.headers["x-content-type-options"] == "nosniff"
    assert r.headers["x-frame-options"] == "DENY"
    assert r.headers["x-request-id"]
    body = r.json()
    assert body["status"] == "ok"
    assert body["store_mode"] == "local"

    st = client.get("/stats")
    assert st.status_code == 200
    assert st.json()["index"]["chunks"] == 0


def test_document_crud_query_cache_feedback_and_export():
    client = make_client()
    ing = client.post("/documents", json={
        "source": "refund.md",
        "strategy": "markdown",
        "text": "# Refunds\nRefund requests require an order number within thirty days.",
    })
    assert ing.status_code == 200
    assert ing.json()["chunks"] == 1

    listing = client.get("/documents").json()
    assert len(listing) == 1 and listing[0]["source"] == "refund.md"

    q1 = client.post("/query", json={"question": "refund order number", "hybrid": True, "trace": True}).json()
    assert q1["mode"] == "extractive"
    assert q1["cached"] is False
    assert len(q1["trace"]) == 4

    q2 = client.post("/query", json={"question": "refund order number", "hybrid": True}).json()
    assert q2["cached"] is True
    assert "trace" not in q2

    fb = client.post(f"/history/{q1['query_id']}/feedback", json={"rating": "up", "comment": "Accurate"})
    assert fb.status_code == 200
    assert fb.json()["feedback"]["rating"] == "up"

    md = client.get(f"/export/{q1['query_id']}?format=markdown")
    assert md.status_code == 200
    assert "refund.md" in md.text

    dbg = client.post("/retrieve", json={"question": "order number", "hybrid": True})
    assert dbg.status_code == 200
    assert dbg.json()["count"] == 1

    deleted = client.delete("/documents/refund.md")
    assert deleted.status_code == 200
    assert client.get("/documents/refund.md").status_code == 404


def test_batch_upload_demo_seed_eval_and_snapshots():
    client = make_client()
    seed = client.post("/demo/seed")
    assert seed.status_code == 200
    assert seed.json()["seeded_documents"] == 3

    ev = client.post("/eval/synthetic")
    assert ev.status_code == 200
    assert ev.json()["hit_rate"] == 1.0
    assert ev.json()["abstain_accuracy"] == 1.0

    snap = client.get("/index/export").json()
    client.post("/documents/clear")
    assert client.get("/stats").json()["index"]["chunks"] == 0

    imp = client.post("/index/import", json=snap)
    assert imp.status_code == 200
    assert imp.json()["loaded_chunks"] == len(snap["chunks"])

    up = client.post("/documents/upload-text", json={
        "filename": "notes.jsonl",
        "content": '{"source": "n1", "text": "Blue green deployments reduce downtime."}',
    })
    assert up.status_code == 200
    assert up.json()["documents"] == 1

    batch_q = client.post("/query/batch", json={"queries": [{"question": "API keys"}, {"question": "moon gravity"}]})
    assert batch_q.status_code == 200
    assert batch_q.json()["count"] == 2


def test_playground_ui_routes_served():
    client = make_client()
    home = client.get("/")
    assert home.status_code == 200
    assert "CortexAI" in home.text
    assert client.get("/static/style.css").status_code == 200
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/static/secret.env").status_code == 404
