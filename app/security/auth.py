"""API-key authentication.

- Keys are stored only as HMAC-SHA256(pepper, key). Raw keys are never stored or logged.
- The caller's team comes from the key record, never from the request body or the question.
- The key file is reloaded when it changes, so revoking a key takes effect without a restart.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from starlette.types import ASGIApp, Receive, Scope, Send

from app.audit import AuditLogger

KEY_PREFIX = "ska_"
PUBLIC_PATHS = {"/healthz", "/docs", "/redoc", "/openapi.json"}
UNAUTHORIZED_BODY = b'{"detail":"Unauthorized"}'


@dataclass(frozen=True)
class Principal:
    key_id: str
    team: str


def hash_key(raw_key: str, pepper: str) -> str:
    return hmac.new(pepper.encode(), raw_key.encode(), hashlib.sha256).hexdigest()


def generate_key() -> str:
    return KEY_PREFIX + secrets.token_urlsafe(24)


def extract_key(headers: Mapping[str, str] | None) -> str | None:
    """Read the key from `X-API-Key` or `Authorization: Bearer <key>` (header names are case-insensitive)."""
    if not headers:
        return None
    lowered = {k.lower(): v for k, v in headers.items()}
    key = lowered.get("x-api-key")
    if not key:
        auth = lowered.get("authorization", "")
        if auth.lower().startswith("bearer "):
            key = auth[7:]
    key = (key or "").strip()
    return key or None


class KeyStore:
    def __init__(self, path: Path, pepper: str):
        self.path = Path(path)
        self.pepper = pepper
        self._lock = threading.Lock()
        self._mtime: float | None = None
        self._records: list[dict] = []

    def _maybe_reload(self) -> None:
        try:
            mtime = self.path.stat().st_mtime
        except FileNotFoundError:
            self._records, self._mtime = [], None
            return
        if mtime != self._mtime:
            with self._lock:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                self._records = list(data.get("keys", []))
                self._mtime = mtime

    def authenticate(self, raw_key: str | None) -> Principal | None:
        """Return the Principal for a valid, non-revoked key, else None.

        Every record is compared with a constant-time check, so timing does not depend on
        which record matches or whether the key exists.
        """
        if not raw_key:
            return None
        self._maybe_reload()
        presented = hash_key(raw_key, self.pepper)
        match = None
        for rec in self._records:
            if hmac.compare_digest(presented, rec.get("hash", "")):
                match = rec
        if match is None or match.get("revoked"):
            return None
        return Principal(key_id=match["key_id"], team=match["team"])

    def principal_from_headers(self, headers: Mapping[str, str] | None) -> Principal | None:
        return self.authenticate(extract_key(headers))


class APIKeyMiddleware:
    """Pure ASGI middleware: rejects unauthenticated requests with 401 before any route or MCP handler runs."""

    def __init__(self, app: ASGIApp, keystore: KeyStore, audit: AuditLogger):
        self.app = app
        self.keystore = keystore
        self.audit = audit

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        request_id = uuid.uuid4().hex[:12]
        state = scope.setdefault("state", {})
        state["request_id"] = request_id
        path = scope.get("path", "")

        async def send_with_request_id(message):
            if message["type"] == "http.response.start":
                headers = list(message.get("headers", []))
                headers.append((b"x-request-id", request_id.encode()))
                message["headers"] = headers
            await send(message)

        if path in PUBLIC_PATHS or scope.get("method") == "OPTIONS":
            await self.app(scope, receive, send_with_request_id)
            return

        headers = {k.decode("latin-1"): v.decode("latin-1") for k, v in scope.get("headers", [])}
        started = time.perf_counter()
        principal = self.keystore.principal_from_headers(headers)
        if principal is None:
            self.audit.record(
                request_id=request_id,
                key_id=None,
                team=None,
                channel="mcp" if path.startswith("/mcp") else "api",
                tool=path,
                query=None,
                outcome="unauthorized",
                latency_ms=(time.perf_counter() - started) * 1000,
            )
            await send_with_request_id(
                {
                    "type": "http.response.start",
                    "status": 401,
                    "headers": [
                        (b"content-type", b"application/json"),
                        (b"www-authenticate", b'Bearer realm="knowledge"'),
                    ],
                }
            )
            await send_with_request_id({"type": "http.response.body", "body": UNAUTHORIZED_BODY})
            return

        state["principal"] = principal
        await self.app(scope, receive, send_with_request_id)
