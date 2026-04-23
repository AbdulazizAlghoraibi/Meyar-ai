"""
Meyar Security Middleware
==========================
API Key authentication and sliding-window rate limiting
for production-grade API security.
"""

import os
import time
import logging
from collections import defaultdict
from fastapi import Request, HTTPException, Security
from fastapi.security import APIKeyHeader
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────
# API Key Authentication
# ──────────────────────────────────────────────

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


async def verify_api_key(api_key: str = Security(api_key_header)):
    """
    Dependency: validates the X-API-Key header against the configured key.
    Skips validation if MEYAR_AUTH_ENABLED is not set (dev mode).
    """
    auth_enabled = os.getenv("MEYAR_AUTH_ENABLED", "false").lower() == "true"

    if not auth_enabled:
        return "dev-mode"

    expected_key = os.getenv("MEYAR_API_KEY")
    if not expected_key:
        logger.error("[Security] MEYAR_API_KEY env var not set but auth is enabled!")
        raise HTTPException(
            status_code=500,
            detail="Server misconfiguration: API key not set"
        )

    if not api_key or api_key != expected_key:
        logger.warning(f"[Security] Invalid API key attempt from request")
        raise HTTPException(
            status_code=403,
            detail="Invalid or missing API key. Provide a valid X-API-Key header."
        )

    return api_key


# ──────────────────────────────────────────────
# Rate Limiting Middleware
# ──────────────────────────────────────────────

class RateLimitMiddleware(BaseHTTPMiddleware):
    """
    Sliding-window rate limiter based on client IP.
    Limits the number of requests per client within a time window.
    
    Args:
        app: FastAPI application instance
        max_requests: Maximum number of requests allowed per window
        window_seconds: Time window in seconds
        
    Returns 429 Too Many Requests when limit is exceeded.
    """

    def __init__(self, app, max_requests: int = 10, window_seconds: int = 60):
        super().__init__(app)
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self.clients: dict[str, list[float]] = defaultdict(list)

    # Paths exempt from rate limiting (read-only / polling / docs)
    EXEMPT_PREFIXES = (
        "/api/health", "/api/audit/status/",
        "/health", "/docs", "/openapi.json", "/redoc",
    )

    async def dispatch(self, request: Request, call_next):
        # Skip rate limiting for exempt paths
        if any(request.url.path.startswith(p) for p in self.EXEMPT_PREFIXES):
            return await call_next(request)

        client_ip = request.client.host if request.client else "unknown"
        now = time.time()

        # Clean expired timestamps
        self.clients[client_ip] = [
            ts for ts in self.clients[client_ip]
            if now - ts < self.window_seconds
        ]

        # Check limit — return JSONResponse (not HTTPException)
        # HTTPException cannot be raised inside BaseHTTPMiddleware;
        # it runs above FastAPI's exception handlers and would crash.
        if len(self.clients[client_ip]) >= self.max_requests:
            retry_after = int(
                self.window_seconds - (now - self.clients[client_ip][0])
            )
            logger.warning(
                f"[RateLimit] Client {client_ip} exceeded limit "
                f"({self.max_requests}/{self.window_seconds}s). "
                f"Retry after {retry_after}s"
            )
            return JSONResponse(
                status_code=429,
                content={"detail": f"Rate limit exceeded. Try again in {retry_after} seconds."},
                headers={"Retry-After": str(retry_after)},
            )

        # Record this request
        self.clients[client_ip].append(now)

        # Add rate limit headers to response
        response = await call_next(request)
        remaining = self.max_requests - len(self.clients[client_ip])
        response.headers["X-RateLimit-Limit"] = str(self.max_requests)
        response.headers["X-RateLimit-Remaining"] = str(remaining)
        response.headers["X-RateLimit-Window"] = f"{self.window_seconds}s"

        return response


# ──────────────────────────────────────────────
# Request Logging Middleware
# ──────────────────────────────────────────────

class RequestLoggingMiddleware(BaseHTTPMiddleware):
    """Logs all incoming API requests with timing information."""

    async def dispatch(self, request: Request, call_next):
        start = time.time()
        client_ip = request.client.host if request.client else "unknown"

        response = await call_next(request)

        duration_ms = round((time.time() - start) * 1000, 2)
        logger.info(
            f"[API] {request.method} {request.url.path} "
            f"| Status: {response.status_code} "
            f"| Client: {client_ip} "
            f"| Duration: {duration_ms}ms"
        )

        response.headers["X-Response-Time"] = f"{duration_ms}ms"
        return response
