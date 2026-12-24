"""Operator vs listener.

The operator configures, installs, tests and speaks, all of which use this
machine or the owner's API keys. Anyone else holding a guest session may only
listen and read status.

Operator = a browser on this computer (loopback, localhost Host header, no
proxy), or anyone holding the operator token. `BP_REQUIRE_OPERATOR_TOKEN=1`
turns the loopback shortcut off.
"""
import os
import secrets
from http.cookies import CookieError, SimpleCookie
from pathlib import Path
from urllib.parse import parse_qs

TOKEN_FILE = Path(__file__).resolve().parents[2] / ".operator_token"
COOKIE = "bp_operator"
_LOCAL_CLIENTS = {"127.0.0.1", "::1"}
_LOCAL_NAMES = {"localhost", "127.0.0.1", "::1"}
_SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}
_PRIVATE_READS = ("/api/voice-reference", "/api/metrics", "/api/jobs/", "/api/ratings", "/speaker_voices/")


def operator_token() -> str:
    """BP_OPERATOR_TOKEN, else a random token generated once into a 0600 file."""
    token = os.environ.get("BP_OPERATOR_TOKEN", "").strip()
    if token:
        return token
    try:
        fd = os.open(TOKEN_FILE, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        return TOKEN_FILE.read_text(encoding="utf-8").strip()
    with os.fdopen(fd, "w") as out:
        token = secrets.token_urlsafe(32)
        out.write(token)
    return token


def _matches(candidate: str) -> bool:
    token = operator_token()
    return bool(candidate and token) and secrets.compare_digest(candidate.encode(), token.encode())


def _host_name(host_header: str) -> str:
    if host_header.startswith("["):
        return host_header[1:].partition("]")[0]
    return host_header.partition(":")[0]


def is_local_operator(client_host: str, headers) -> bool:
    if os.environ.get("BP_REQUIRE_OPERATOR_TOKEN") == "1":
        return False
    if "x-forwarded-for" in headers or "forwarded" in headers:
        return False
    return client_host in _LOCAL_CLIENTS and _host_name(headers.get("host", "")).lower() in _LOCAL_NAMES


def _is_operator(scope, headers) -> bool:
    client = (scope.get("client") or ("", 0))[0]
    if is_local_operator(client, headers):
        return True
    if _matches(headers.get("x-operator-token", "")):
        return True
    try:
        morsel = SimpleCookie(headers.get("cookie", "")).get(COOKIE)
    except CookieError:
        return False
    return morsel is not None and _matches(morsel.value)


def _needs_operator(scope, query) -> bool:
    path = scope["path"]
    if scope["type"] == "websocket":
        if path == "/ws/listen":
            return query.get("role", ["listener"])[0][:16] == "speaker"
        return True
    if path == "/api/guest":
        return False
    return scope["method"] not in _SAFE_METHODS or path.startswith(_PRIVATE_READS)


class OperatorGate:
    """Pure ASGI, so one rule covers HTTP and WebSocket routes, including new ones."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] not in ("http", "websocket"):
            return await self.app(scope, receive, send)
        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers", [])}
        query = parse_qs(scope.get("query_string", b"").decode("latin-1"))

        offered = query.get("operator", [""])[0]
        if scope["type"] == "http" and scope["method"] == "GET" and offered and _matches(offered):
            secure = "; Secure" if scope.get("scheme") == "https" else ""
            cookie = f"{COOKIE}={offered}; Path=/; HttpOnly; SameSite=Strict; Max-Age=2592000{secure}"
            await send({"type": "http.response.start", "status": 303, "headers": [
                (b"location", scope["path"].encode()), (b"set-cookie", cookie.encode()),
                (b"cache-control", b"no-store")]})
            return await send({"type": "http.response.body", "body": b""})

        if _needs_operator(scope, query) and not _is_operator(scope, headers):
            if scope["type"] == "websocket":
                await receive()  # websocket.connect
                await send({"type": "websocket.accept"})
                return await send({"type": "websocket.close", "code": 4003, "reason": "Operator access required"})
            body = b'{"detail":"Operator access required. Open the operator link printed when the server started."}'
            await send({"type": "http.response.start", "status": 403, "headers": [
                (b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]})
            return await send({"type": "http.response.body", "body": body})

        return await self.app(scope, receive, send)
