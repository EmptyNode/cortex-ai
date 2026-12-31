from fastapi import FastAPI
from fastapi.testclient import TestClient
from cortex.middleware import ApiKeyAuthMiddleware, RateLimitMiddleware, SecurityHeadersMiddleware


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


def test_api_key_auth_middleware_protects_private_routes():
    app = FastAPI()
    app.add_middleware(ApiKeyAuthMiddleware, api_key="secret-token")

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/stats")
    def stats():
        return {"chunks": 0}

    client = TestClient(app)
    assert client.get("/health").status_code == 200
    assert client.get("/stats").status_code == 401
    assert client.get("/stats", headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.get("/stats", headers={"X-API-Key": "secret-token"}).status_code == 200
    assert client.get("/stats", headers={"Authorization": "Bearer secret-token"}).status_code == 200
