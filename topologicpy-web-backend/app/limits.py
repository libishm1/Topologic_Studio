"""Request body limits, counted on the bytes that arrive.

``Content-Length`` is optional and set by the client, so it can refuse a
request early but cannot be the only check.
"""
from __future__ import annotations

from fastapi import HTTPException

from .config import settings

_MIB = 1024 * 1024
#: Room for the form fields and multipart framing around an uploaded file.
_FORM_ROOM = _MIB


def body_limit(path: str, content_type: str) -> int:
    """The largest body, in bytes, this request may send."""
    if path.startswith("/api/") and not content_type.startswith("multipart/"):
        return settings.max_json_mib * _MIB
    return settings.max_upload_mib * _MIB + _FORM_ROOM


class BodyLimitMiddleware:
    """Answers 413 once a request body passes its limit."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = {k.lower(): v for k, v in scope.get("headers", [])}
        limit = body_limit(
            scope.get("path", ""), headers.get(b"content-type", b"").decode("latin-1").lower()
        )
        declared = headers.get(b"content-length", b"")
        too_long = declared.isdigit() and int(declared[:20]) > limit
        seen = 0

        async def limited():
            nonlocal seen
            if too_long:
                raise _too_large(limit)
            message = await receive()
            if message["type"] == "http.request":
                seen += len(message.get("body", b""))
                if seen > limit:
                    raise _too_large(limit)
            return message

        await self.app(scope, limited, send)


def _too_large(limit: int) -> HTTPException:
    return HTTPException(status_code=413, detail=f"Request larger than {limit // _MIB} MiB.")
