"""Topologic Studio Next - FastAPI application.

Run locally:

    uvicorn app.main:app --reload --port 8000

Classic's ``main.py`` was a single 2 800-line module that opened with a
``sys.path.append`` to one developer's home directory. This one is an app
factory that wires up routers; every piece of logic lives in a module that can
be imported and tested on its own.
"""
from __future__ import annotations

import logging
from functools import lru_cache
from typing import Any, Dict

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from .config import settings
from .limits import BodyLimitMiddleware, ErrorMiddleware
from .models import HealthResponse
from .store import store

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("topologic-studio")


def create_app() -> FastAPI:
    app = FastAPI(
        title=settings.title,
        version=settings.version,
        description=(
            "Navigation-graph, egress-path and fire-simulation API for "
            "Topologic Studio Next."
        ),
    )

    # Added first, so they run inside CORS and their 413 and 500 carry the CORS headers.
    app.add_middleware(ErrorMiddleware)
    app.add_middleware(BodyLimitMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        # No cookies or authorization headers are used.
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    # Graph payloads are base64 arrays; gzip roughly halves them again. SSE is
    # excluded automatically because its chunks fall under the size threshold.
    app.add_middleware(GZipMiddleware, minimum_size=1024)

    from .routers import ifc, simulation

    app.include_router(ifc.router)
    app.include_router(simulation.router)

    # The legacy TopologicPy JSON contract needs the native topologic backend.
    # If that is missing the rest of the API must still start, so the import is
    # guarded and the failure is reported through /health.
    try:
        from .legacy import contract

        app.include_router(contract.router)
        app.state.legacy_available = True
        app.state.legacy_error = None
    except Exception as exc:  # pragma: no cover - environment dependent
        logger.warning("Legacy topology router unavailable: %s", exc)
        app.state.legacy_available = False
        app.state.legacy_error = str(exc)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_: Request, exc: RequestValidationError) -> JSONResponse:
        """FastAPI's 422 without the rejected value: an infinite number cannot
        be written back as JSON, and made the answer a 500."""
        detail = [{k: e[k] for k in ("type", "loc", "msg") if k in e} for e in exc.errors()]
        return JSONResponse(status_code=422, content={"detail": detail})

    @app.get("/health", response_model=HealthResponse, tags=["meta"])
    async def health() -> HealthResponse:
        # Asked for while every worker thread may be busy, and by the host that
        # restarts the server when no answer comes: it waits for no thread once
        # the versions have been read.
        if not _versions.cache_info().currsize:
            await run_in_threadpool(_versions)
        topologicpy, ifcopenshell = _versions()
        return HealthResponse(
            status="ok",
            version=settings.version,
            topologicpy=topologicpy,
            ifcopenshell=ifcopenshell,
            graphs=store.summary(),
        )

    @app.get("/api/capabilities", tags=["meta"])
    def capabilities() -> Dict[str, Any]:
        """What this backend can actually do right now.

        The frontend reads this on boot so it can disable features the server
        cannot serve, instead of surfacing a 500 when the user clicks.
        """
        topo = _topologicpy_info()
        return {
            "version": settings.version,
            "engines": ["fast"] + (["topologicpy"] if topo.get("usable") else []),
            "fire_models": ["radial", "flood", "temperature"],
            "legacy_topology": bool(getattr(app.state, "legacy_available", False)),
            "legacy_error": getattr(app.state, "legacy_error", None),
            "server_side_ifc": _ifcopenshell_version() is not None,
            "alternatives": ["distinct", "yen"],
            # TGraph.KShortestPaths arrives in topologicpy 0.9.87; without it,
            # "yen" runs on the built-in engine for both engine choices.
            "tgraph_k_shortest_paths": _has_k_shortest_paths(),
            "navigation_check": bool(
                topo.get("usable")
                and _navigation_available()
                and _ifcopenshell_version() is not None
            ),
            "limits": {
                "max_graph_nodes": settings.max_graph_nodes,
                "max_upload_mib": settings.max_upload_mib,
                "max_topology_mib": settings.max_topology_mib,
                "graph_cache_size": settings.graph_cache_size,
            },
            "topologicpy": topo,
        }

    return app


def _topologicpy_info() -> Dict[str, Any]:
    try:
        from .graphs.topologic_engine import version_info

        return version_info()
    except Exception as exc:  # pragma: no cover
        return {"usable": False, "error": str(exc)}


@lru_cache(maxsize=1)
def _versions():
    return _topologicpy_info(), _ifcopenshell_version()


def _has_k_shortest_paths() -> bool:
    try:
        from .graphs.topologic_engine import has_k_shortest_paths

        return has_k_shortest_paths()
    except Exception:  # pragma: no cover
        return False


def _navigation_available() -> bool:
    try:
        from .graphs.navigation_check import available

        return available()
    except Exception:  # pragma: no cover
        return False


def _ifcopenshell_version():
    """From what the package says of itself: importing it takes as long as the
    rest of this answer, and the image is checked for it when it is built."""
    try:
        from importlib.metadata import version
        from importlib.util import find_spec

        if find_spec("ifcopenshell") is None:
            return None
        return version("ifcopenshell")
    except Exception:
        pass
    try:
        import ifcopenshell

        return getattr(ifcopenshell, "version", "installed")
    except Exception:
        return None


app = create_app()
