"""Single-user FastAPI auth dependencies (DEFAULT_USER_ID = 1) and InternalApiMiddleware."""

from __future__ import annotations

import hmac
import posixpath
from typing import cast
from urllib.parse import unquote

from fastapi import Request
from starlette.responses import PlainTextResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from wiib_common.config import DEFAULT_DEV_INTERNAL_API_TOKEN

DEFAULT_USER_ID = 1
ADMIN_USER_ID = 1
INTERNAL_TOKEN_HEADER = "X-Internal-Token"

_NO_REQUEST = cast(Request, None)


async def get_current_user_id(request: Request = _NO_REQUEST) -> int:
    """FastAPI dependency returning the single local user ID (1)."""
    del request
    return DEFAULT_USER_ID


async def get_optional_user_id(request: Request = _NO_REQUEST) -> int:
    """FastAPI dependency returning the single local user ID (1)."""
    del request
    return DEFAULT_USER_ID


async def require_admin(request: Request = _NO_REQUEST) -> int:
    """FastAPI dependency returning the local admin user ID (1)."""
    del request
    return ADMIN_USER_ID


def _normalize_path(raw_path: str) -> str:
    decoded = unquote(raw_path)
    # Strip path parameters like /internal;a=b/foo
    segments = [seg.split(";", 1)[0] for seg in decoded.split("/")]
    cleaned = "/".join(segments)
    norm = posixpath.normpath(cleaned)
    if decoded.endswith("/") and not norm.endswith("/"):
        norm += "/"
    return norm


class InternalApiMiddleware:
    """Pure ASGI middleware enforcing X-Internal-Token on /internal/** (HTTP 401 on failure)."""

    def __init__(self, app: ASGIApp, internal_api_token: str = DEFAULT_DEV_INTERNAL_API_TOKEN) -> None:
        self.app = app
        self._token = internal_api_token or ""

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        path = _normalize_path(scope.get("path", ""))
        if path == "/internal" or path.startswith("/internal/"):
            header_val: str | None = None
            for k, v in scope.get("headers", ()):
                if k.lower() == b"x-internal-token":
                    header_val = v.decode("latin-1")
                    break

            if not self._token.strip() or not header_val or not hmac.compare_digest(self._token, header_val):
                resp = PlainTextResponse("internal api unauthorized", status_code=401)
                await resp(scope, receive, send)
                return

        await self.app(scope, receive, send)
