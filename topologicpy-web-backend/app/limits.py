"""Request body limits, counted on the bytes that arrive.

``Content-Length`` is optional and set by the client, so it can refuse a
request early but cannot be the only check.
"""
from __future__ import annotations

import logging
import threading
from contextlib import contextmanager

from fastapi import HTTPException
from fastapi.responses import JSONResponse

from .config import settings

logger = logging.getLogger("topologic-studio")

#: Held by work that takes some hundreds of MB: a cross-check, an IFC read on the
#: server, or a TopologicPy export. Two at once do not fit 512 MB.
heavy = threading.Lock()
#: How long such work waits for another to end: each one waiting holds a worker
#: thread, and there are 40 for every route.
HEAVY_WAIT = 1.0


def server_busy(instead: str = "") -> HTTPException:
    return HTTPException(
        status_code=503,
        detail=f"The server is busy with another model. Try again in a minute{instead}.",
        headers={"Retry-After": "60"},
    )


@contextmanager
def heavy_work(instead: str = ""):
    """Hold ``heavy``, or answer 503 when another holds it."""
    if not heavy.acquire(timeout=HEAVY_WAIT):
        raise server_busy(instead)
    try:
        yield
    finally:
        heavy.release()


_MIB = 1024 * 1024
#: Room for the form fields and multipart framing around an uploaded file.
_FORM_ROOM = _MIB


def body_limit(path: str, content_type: str) -> int:
    """The largest body, in bytes, this request may send."""
    if _is_form(content_type):
        return settings.max_upload_mib * _MIB + _FORM_ROOM
    if path == "/upload-topology":
        return settings.max_topology_mib * _MIB
    return settings.max_json_mib * _MIB


def _is_form(content_type: str) -> bool:
    return content_type.startswith("multipart/")


class BodyLimitMiddleware:
    """Answers 413 once a request body passes its limit."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = {k.lower(): v for k, v in scope.get("headers", [])}
        content_type = headers.get(b"content-type", b"").decode("latin-1").lower()
        limit = body_limit(scope.get("path", ""), content_type)
        # The limit of the file itself, which is what the sender knows.
        told = limit - _FORM_ROOM if _is_form(content_type) else limit
        declared = headers.get(b"content-length", b"")
        too_long = declared.isdigit() and int(declared[:20]) > limit
        seen = 0

        async def limited():
            nonlocal seen
            if too_long:
                raise _too_large(told)
            message = await receive()
            if message["type"] == "http.request":
                seen += len(message.get("body", b""))
                if seen > limit:
                    raise _too_large(told)
            return message

        await self.app(scope, limited, send)


class ErrorMiddleware:
    """Answers an unexpected error with a JSON 500. It runs inside CORS, so the
    browser may read the answer; Starlette's own 500 is made outside it, and the
    page took that for a server that is gone."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        begun = False

        async def noting(message):
            nonlocal begun
            begun = begun or message["type"] == "http.response.start"
            await send(message)

        try:
            await self.app(scope, receive, noting)
        except Exception:
            # An answer already on its way cannot be replaced.
            if begun:
                raise
            logger.exception("%s %s failed", scope.get("method"), scope.get("path"))
            answer = JSONResponse({"detail": "The server could not process this request."}, status_code=500)
            await answer(scope, receive, send)


def _too_large(limit: int) -> HTTPException:
    return HTTPException(status_code=413, detail=f"Request larger than {limit // _MIB} MiB.")
