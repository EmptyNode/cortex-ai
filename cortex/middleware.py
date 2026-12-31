"""FastAPI security, request tracing, API key auth, and rate-limiting middleware."""
from __future__ import annotations

import hmac
import threading
import time
from uuid import uuid4

from fastapi import Request
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

_PUBLIC_PATHS = frozenset({"/", "/health", "/docs", "/redoc", "/openapi.json"})


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        req_id = request.headers.get("x-request-id")
        if not req_id or len(req_id) > 64:
            req_id = str(uuid4())
        started = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
        response.headers["X-Request-Id"] = req_id
        response.headers["X-Process-Time-Ms"] = str(elapsed_ms)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        return response


class ApiKeyAuthMiddleware(BaseHTTPMiddleware):
    """Optional API-key protection via X-API-Key or Authorization: Bearer <key>."""

    def __init__(self, app, api_key: str | None = None) -> None:
        super().__init__(app)
        self.api_key = (api_key or "").strip() or None

    async def dispatch(self, request: Request, call_next):
        if not self.api_key:
            return await call_next(request)
        path = request.url.path
        if path in _PUBLIC_PATHS or path.startswith("/static/"):
            return await call_next(request)

        provided = request.headers.get("x-api-key", "").strip()
        if not provided:
            auth = request.headers.get("authorization", "")
            if auth.lower().startswith("bearer "):
                provided = auth[7:].strip()

        if not provided or not hmac.compare_digest(provided, self.api_key):
            return JSONResponse(
                status_code=401,
                content={"error": "Valid API key required (X-API-Key or Bearer token)", "code": "UNAUTHORIZED"},
            )
        return await call_next(request)


class RateLimitMiddleware(BaseHTTPMiddleware):
    def __init__(self, app, max_requests: int = 120, window_seconds: int = 60) -> None:
        super().__init__(app)
        self.max_requests = max(1, max_requests)
        self.window_seconds = max(1, window_seconds)
        self._buckets: dict[str, tuple[int, float]] = {}
        self._lock = threading.Lock()

    async def dispatch(self, request: Request, call_next):
        key = request.client.host if request.client else "local"
        now = time.monotonic()
        with self._lock:
            count, reset_at = self._buckets.get(key, (0, now + self.window_seconds))
            if now >= reset_at:
                count, reset_at = 0, now + self.window_seconds
            count += 1
            self._buckets[key] = (count, reset_at)
            remaining = max(0, self.max_requests - count)
            retry_after = max(1, int(reset_at - now))
            if len(self._buckets) > 500:
                expired = [k for k, (_, exp) in self._buckets.items() if now >= exp]
                for k in expired:
                    del self._buckets[k]

        if count > self.max_requests:
            return JSONResponse(
                status_code=429,
                content={"error": "Rate limit exceeded", "code": "RATE_LIMITED"},
                headers={
                    "Retry-After": str(retry_after),
                    "X-RateLimit-Limit": str(self.max_requests),
                    "X-RateLimit-Remaining": "0",
                },
            )

        response = await call_next(request)
        response.headers["X-RateLimit-Limit"] = str(self.max_requests)
        response.headers["X-RateLimit-Remaining"] = str(remaining)
        return response
