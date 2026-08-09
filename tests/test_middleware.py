from fastapi import FastAPI
from fastapi.testclient import TestClient
from cortex.middleware import RateLimitMiddleware, SecurityHeadersMiddleware


def test_rate_limit_middleware_returns_429_when_exceeded():
    app = FastAPI()
    app.add_middleware(SecurityHeadersMiddleware)
    app.add_middleware(RateLimitMiddleware, max_requests=2, window_seconds=60)

    @app.get("/ping")
    def ping():
        return {"ok": True}

    client = TestClient(app)
    assert client.get("/ping").status_code == 200
    assert client.get("/ping").status_code == 200
    blocked = client.get("/ping")
    assert blocked.status_code == 429
    assert blocked.json()["code"] == "RATE_LIMITED"
    assert "retry-after" in blocked.headers
