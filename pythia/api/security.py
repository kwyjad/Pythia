# Pythia
# Copyright (c) 2025 Kevin Wyjad
# Licensed under the Pythia Non-Commercial Public License v1.0.
# See the LICENSE file in the project root for details.

"""Request-level protections for the public API: rate limits and headers.

The API is read-only and public, so the threats worth guarding against are
load (one client keeping the 2 GB instance busy with heavy queries until it
is OOM-killed) and disclosure (a browser treating a response as something
other than what it is). Both are handled here, in process, with no new
dependency.

The limiter is a token bucket per client and per route group. Which client a
request comes from is read from ONE header the edge writes itself, never
from a header the visitor can write. Render's edge is Cloudflare, which sets
``CF-Connecting-IP`` on every request and overwrites any value the visitor
sent; ``X-Forwarded-For`` is appended to, not cleared, so its first hop is
whatever the visitor typed and keying on it gave a forger a fresh bucket on
every call. The header name is ``PYTHIA_CLIENT_IP_HEADER`` (default
``cf-connecting-ip``; empty means the socket peer only), so leaving Render is
one setting. A value that is not an IP address, or a missing header, falls
back to the socket peer; no hop of ``X-Forwarded-For`` is ever read.

Behind a proxy the socket peer is the proxy, so a fallback puts every visitor
in one bucket. That is the safe direction, and the debug-token route
``/v1/diagnostics/memory`` counts requests keyed each way so the owner can
see which is in use. The heavy groups also carry a ceiling over ALL clients
together (``_GROUP_CEILINGS``), so no number of clients, real or forged, can
spend more than a bounded rate on them.
"""

from __future__ import annotations

import ipaddress
import os
import threading
import time
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response


@dataclass(frozen=True)
class Bucket:
    """Capacity in requests, refilled at ``per_minute`` requests a minute."""

    name: str
    capacity: float
    per_minute: float


# Heavier routes get smaller buckets. Order matters: the first prefix that
# matches wins, so the specific ones come before "/v1/".
_GROUPS: Tuple[Tuple[str, Bucket], ...] = (
    ("/v1/downloads/", Bucket("downloads", 10, 10)),
    ("/v1/question_bundle", Bucket("bundle", 30, 30)),
    ("/v1/llm_call_text", Bucket("bundle", 30, 30)),
    ("/v1/forecasts/", Bucket("forecasts", 30, 30)),
    ("/v1/diagnostics/", Bucket("diagnostics", 60, 60)),
    ("/v1/debug/", Bucket("debug", 30, 30)),
    ("/v1/admin/", Bucket("admin", 5, 5)),
    ("/v1/", Bucket("default", 240, 240)),
)

# A ceiling over every client together, for the groups whose requests are
# expensive. Sized at several times one client's bucket, so one ordinary
# client never meets it and a crowd of clients (or forged keys) is bounded.
_GROUP_CEILING_FACTOR = 5
_GROUP_CEILINGS: Dict[str, Bucket] = {
    name: Bucket(name, capacity * _GROUP_CEILING_FACTOR, per_minute * _GROUP_CEILING_FACTOR)
    for name, capacity, per_minute in (
        ("downloads", 10, 10),
        ("bundle", 30, 30),
        ("forecasts", 30, 30),
        ("diagnostics", 60, 60),
    )
}
_ALL_CLIENTS = "*all-clients*"

# Never limited: Render's health check polls this, and a 429 there would get
# the instance restarted.
_EXEMPT = ("/v1/health",)


def _scale() -> float:
    """``PYTHIA_RATE_LIMIT_SCALE`` multiplies every bucket; 0 disables."""

    raw = os.getenv("PYTHIA_RATE_LIMIT_SCALE")
    if raw is None and "PYTEST_CURRENT_TEST" in os.environ:
        # The API test suites drive hundreds of requests through one shared
        # limiter; a test of the limiter sets the scale explicitly.
        return 0.0
    try:
        return max(0.0, float(raw if raw is not None else "1"))
    except ValueError:
        return 1.0


def bucket_for(path: str) -> Optional[Bucket]:
    if path in _EXEMPT:
        return None
    for prefix, bucket in _GROUPS:
        if path.startswith(prefix):
            return bucket
    return None


DEFAULT_CLIENT_IP_HEADER = "cf-connecting-ip"

_COUNTS_LOCK = threading.Lock()
_KEY_SOURCE_COUNTS: Dict[str, int] = {"header": 0, "peer": 0}


def client_ip_header() -> str:
    """The one header trusted to name the client; empty means none."""

    raw = os.getenv("PYTHIA_CLIENT_IP_HEADER")
    if raw is None:
        return DEFAULT_CLIENT_IP_HEADER
    return raw.strip().lower()


def resolve_client(request: Request) -> Tuple[str, str]:
    """Return ``(key, source)``; source is ``header`` or ``peer``.

    Only the configured edge header is read, and only a value that parses as
    an IP address is used. Nothing from ``X-Forwarded-For`` is ever read: the
    visitor writes its first hop.
    """

    header = client_ip_header()
    if header:
        value = (request.headers.get(header) or "").strip()
        if value:
            try:
                return str(ipaddress.ip_address(value)), "header"
            except ValueError:
                pass
    return (request.client.host if request.client else "unknown"), "peer"


def client_key(request: Request) -> str:
    return resolve_client(request)[0]


def key_source_counts() -> Dict[str, int]:
    """Requests keyed by the edge header and by the socket peer since start."""

    with _COUNTS_LOCK:
        return dict(_KEY_SOURCE_COUNTS)


def _count_key_source(source: str) -> None:
    with _COUNTS_LOCK:
        _KEY_SOURCE_COUNTS[source] = _KEY_SOURCE_COUNTS.get(source, 0) + 1


def reset_key_source_counts() -> None:
    with _COUNTS_LOCK:
        for name in _KEY_SOURCE_COUNTS:
            _KEY_SOURCE_COUNTS[name] = 0


class RateLimiter:
    """Token buckets keyed by (client, group). Thread-safe, bounded memory."""

    MAX_KEYS = 50_000

    def __init__(self, clock=time.monotonic) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._state: Dict[Tuple[str, str], Tuple[float, float]] = {}

    def reset(self) -> None:
        with self._lock:
            self._state.clear()

    def take(self, client: str, bucket: Bucket, scale: float = 1.0) -> Optional[float]:
        """Spend one token. Returns None when allowed, else seconds to wait."""

        capacity = bucket.capacity * scale
        rate = bucket.per_minute * scale / 60.0
        now = self._clock()
        key = (client, bucket.name)
        with self._lock:
            if len(self._state) > self.MAX_KEYS:
                # A flood of forged client keys must not grow memory without
                # bound; dropping every bucket is crude and correct.
                self._state.clear()
            tokens, last = self._state.get(key, (capacity, now))
            tokens = min(capacity, tokens + (now - last) * rate)
            if tokens >= 1.0:
                self._state[key] = (tokens - 1.0, now)
                return None
            self._state[key] = (tokens, now)
            return (1.0 - tokens) / rate if rate > 0 else 60.0


LIMITER = RateLimiter()


def _too_many(wait: float) -> JSONResponse:
    return JSONResponse(
        {"detail": "Too many requests"},
        status_code=429,
        headers={"Retry-After": str(int(wait) + 1)},
    )


class RateLimitMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next) -> Response:
        if request.method != "OPTIONS":
            bucket = bucket_for(request.url.path)
            if bucket is not None:
                key, source = resolve_client(request)
                _count_key_source(source)
                scale = _scale()
                if scale > 0:
                    wait = LIMITER.take(key, bucket, scale)
                    if wait is not None:
                        return _too_many(wait)
                    ceiling = _GROUP_CEILINGS.get(bucket.name)
                    if ceiling is not None:
                        wait = LIMITER.take(_ALL_CLIENTS, ceiling, scale)
                        if wait is not None:
                            return _too_many(wait)
        return await call_next(request)


SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "strict-origin-when-cross-origin",
    "X-Frame-Options": "DENY",
    "Strict-Transport-Security": "max-age=31536000; includeSubDomains",
    # The API serves JSON, CSV and files; none of it is a page to render.
    "Content-Security-Policy": "default-src 'none'; frame-ancestors 'none'",
}


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next) -> Response:
        response = await call_next(request)
        for name, value in SECURITY_HEADERS.items():
            response.headers.setdefault(name, value)
        return response


def docs_enabled() -> bool:
    """Interactive docs and the OpenAPI schema are off unless asked for."""

    return os.getenv("PYTHIA_API_DOCS", "0").strip() in ("1", "true", "yes")
