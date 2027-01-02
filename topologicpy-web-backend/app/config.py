"""Runtime configuration for the Topologic Studio Next backend.

Everything here is driven by environment variables so the same image runs
locally, in Docker and on Render without code edits.  The classic backend
carried a hard-coded ``sys.path.append`` to a developer's machine; that is
deliberately gone.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import List


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw)
    except ValueError:
        return default


DEFAULT_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:4173",
    "http://127.0.0.1:4173",
]


@dataclass(frozen=True)
class Settings:
    title: str = "Topologic Studio Next API"
    version: str = "0.4.1"

    perf_log: bool = field(default_factory=lambda: _env_bool("PERF_LOG", False))

    #: Maximum number of graphs kept in memory at once (LRU eviction).
    graph_cache_size: int = field(default_factory=lambda: _env_int("GRAPH_CACHE_SIZE", 8))
    #: Seconds before an idle graph is evicted.
    graph_ttl_seconds: float = field(default_factory=lambda: _env_float("GRAPH_TTL_SECONDS", 3600.0))

    #: Hard ceiling on nodes in a navigation graph, protects the server from
    #: pathological uploads.
    max_graph_nodes: int = field(default_factory=lambda: _env_int("MAX_GRAPH_NODES", 60000))
    #: Hard ceiling on the edges of an imported graph. The browser lattice has
    #: at most about four per node.
    max_graph_edges: int = field(default_factory=lambda: _env_int("MAX_GRAPH_EDGES", 300000))
    # The sizes below fit a server with 512 MB, about 200 MB of which it takes
    # before any request. A larger machine can raise them (README.md).
    #: Hard ceiling on a JSON request body, in MiB. Parsed, JSON of many small
    #: lists takes about 26 times its size. The largest graph the limits above
    #: allow is under 5.
    max_json_mib: int = field(default_factory=lambda: _env_int("MAX_JSON_MIB", 8))
    #: The same for a TopologicPy export (/upload-topology), which takes some
    #: 50 times its size.
    max_topology_mib: int = field(default_factory=lambda: _env_int("MAX_TOPOLOGY_MIB", 4))
    #: Longest server-sent fire stream, in seconds, and how many run at once.
    max_stream_seconds: float = field(default_factory=lambda: _env_float("MAX_STREAM_SECONDS", 300.0))
    max_streams: int = field(default_factory=lambda: _env_int("MAX_STREAMS", 8))
    #: Longest server-side policy training, in seconds.
    rl_time_budget: float = field(default_factory=lambda: _env_float("RL_TIME_BUDGET", 10.0))
    #: Hard ceiling on the raw upload size accepted for an IFC file, in MiB. A
    #: cross-check takes about 21 times the file's size.
    max_upload_mib: int = field(default_factory=lambda: _env_int("MAX_UPLOAD_MIB", 15))
    #: Most triangles /upload-ifc turns into an answer.
    max_ifc_triangles: int = field(default_factory=lambda: _env_int("MAX_IFC_TRIANGLES", 100_000))
    #: Longest an IFC may take to convert (/upload-ifc), in seconds, and the
    #: most memory the process that does it may hold, in MiB.
    max_ifc_seconds: float = field(default_factory=lambda: _env_float("MAX_IFC_SECONDS", 300.0))
    max_ifc_memory_mib: int = field(default_factory=lambda: _env_int("MAX_IFC_MEMORY_MIB", 300))

    @property
    def cors_origins(self) -> List[str]:
        origins = list(DEFAULT_ORIGINS)
        extra = os.getenv("CORS_ORIGINS", "")
        for item in extra.split(","):
            item = item.strip()
            if item and item not in origins:
                origins.append(item)
        return origins


settings = Settings()
