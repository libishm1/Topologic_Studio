"""TopologicPy-backed pathfinding, on the modern ``TGraph`` class.

TopologicPy ships two graph classes. The legacy ``Graph`` is object-based: a
vertex is a geometric Vertex, an edge an Edge, and identity has to be recovered
through dictionaries or rounded coordinates. ``TGraph`` (0.9.7x) is
index-based, and that changes the arithmetic completely.

Measured on a 2,601-node / 5,100-edge lattice, topologicpy 0.9.71:

===========================================  =======  =======
approach                                     build    query
===========================================  =======  =======
legacy ``Graph.ByMeshData`` + ShortestPath   2.12 s   4.95 s
``TGraph.ByMeshData`` + ShortestPath         118 ms   9.3 ms
built-in A* (for reference)                  -        5.8 ms
===========================================  =======  =======

So the August conclusion - "TopologicPy is ~100x too slow to route with" - was
a fact about the legacy class, not about TopologicPy. On TGraph it is within
about 1.7x of the hand-written A* *on that lattice*.

That lattice has degree 4. A navigation graph runs at degree ~12, and there
the gap widens: on a 3,111-node / 19,121-edge floor (0.9.86, 2026-10-27)
``TGraph.ShortestPath`` took 27 ms bare and 34 ms with both callbacks, against
3.1 ms for A*, identical cost. Still interactive; no longer "about the same".

``ShortestPath`` returns node indices directly, and those indices are the rows
of :class:`~app.store.NavGraph`, so the coordinate-rounding reverse map the old
implementation needed is gone.

``ByMeshData`` is used rather than the faster ``ByEdgeIndexPairs`` (6 ms) for a
correctness reason: ``ByEdgeIndexPairs`` builds a purely topological graph and
its ``edgeDictionaries`` are *not* read by ``ShortestPath``, so
``edgeKey="Length"`` silently degenerates into counting hops. That is easy to
miss on a unit-spaced test grid, where hop count and distance agree.
``ByMeshData`` carries the coordinates, so ``Length`` is the real edge length.

Hazard weighting and wall blocking go to TGraph as one ``edgeCosts`` array:
the weights (edge lengths without them), with blocked edges at infinity. TGraph
then routes on a cached structure and, with SciPy, searches in compiled code:
on a 2,650-node, 17,018-edge graph a route takes about 1 ms and five Yen
alternatives about 6 ms, against about 37 ms and 120 ms through per-edge Python
callbacks. A TopologicPy without ``edgeCosts`` gets the callbacks
``edgeCostFunc`` / ``edgeFilter``, which receive a dict whose ``index`` is the
edge's row in ``NavGraph.edges``. Either way one cached graph serves every query.
"""
from __future__ import annotations

import logging
import math
import threading
import weakref
from typing import Callable, List, Optional, Tuple

import numpy as np

from ..store import NavGraph

logger = logging.getLogger(__name__)

LENGTH_KEY = "Length"


class TopologicUnavailable(RuntimeError):
    """Raised when topologicpy (or its native core) cannot be used."""


def _tgraph():
    """Import TGraph lazily so the API still boots without topologicpy.

    topologicpy 0.9 split the native backend into a separate ``topologic_core``
    distribution. Importing topologicpy alone succeeds and then every geometry
    call fails deep inside ``Core.Backend()``. Surfacing that here as one clear
    error beats a stack trace per request.
    """
    try:
        from topologicpy.TGraph import TGraph
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise TopologicUnavailable(str(exc)) from exc
    return TGraph


def available() -> bool:
    try:
        TGraph = _tgraph()
        # The build that routing makes, on two nodes. It is pure Python: what
        # needs the geometry kernel asks for it itself (navigation_check).
        return TGraph.ByMeshData([[0, 0, 0], [1, 0, 0]], [[0, 1]], **_plain(TGraph)) is not None
    except Exception:  # pragma: no cover - environment dependent
        return False


def version_info() -> dict:
    info = {
        "topologicpy": None,
        "topologic_core": None,
        "graph_class": "TGraph",
        "usable": False,
        "error": None,
    }
    try:
        import topologicpy

        info["topologicpy"] = getattr(topologicpy, "__version__", "unknown")
    except Exception as exc:
        info["error"] = f"topologicpy import failed: {exc}"
        return info
    # topologicpy 0.9.87+ runs on PythonOCC only and never imports
    # topologic_core, so its absence is not an error. TGraph itself is pure
    # Python, so available() below is the real test.
    try:
        import topologic_core

        info["topologic_core"] = getattr(topologic_core, "__version__", "installed")
    except ImportError:
        pass
    try:
        from OCC import VERSION as occ_version

        info["pythonocc"] = occ_version
    except ImportError:
        info["pythonocc"] = None
    try:
        info["usable"] = available()
        if not info["usable"]:
            info["error"] = "topologicpy imported but TGraph could not be built."
    except Exception as exc:  # pragma: no cover
        info["error"] = str(exc)
    return info


def build_topologic_graph(graph: NavGraph):
    """Build and memoise the TGraph for ``graph``.

    One cached graph serves every query: weighting and blocking are applied per
    call through callbacks rather than by rebuilding.
    """
    cached = getattr(graph, "_topologic", None)
    if cached is not None:
        return cached

    if graph.node_count == 0 or graph.edge_count == 0:
        raise TopologicUnavailable("Graph has no vertices or edges.")
    with _build_lock:
        cached = getattr(graph, "_topologic", None)
        return _build(graph) if cached is None else cached


_build_lock = threading.RLock()
#: The one stored graph that holds a TGraph: it takes about 6 KB a node, 160 MB
#: for the Clinic's 25,000, so eight visitors' would not fit the server.
_holder: Callable[[], Optional[NavGraph]] = lambda: None


def forget() -> None:
    """Drop the TGraph kept. A request still routing on it has its own reference;
    the next one on that graph builds it again."""
    with _build_lock:
        before = _holder()
        if before is not None:
            object.__setattr__(before, "_topologic", None)


def _build(graph: NavGraph):
    global _holder
    forget()

    TGraph = _tgraph()
    built = TGraph.ByMeshData(
        graph.points.astype(float).tolist(),
        graph.edges.astype(int).tolist(),
        **_plain(TGraph),
    )
    if built is None:
        raise TopologicUnavailable("TGraph.ByMeshData returned None.")

    object.__setattr__(graph, "_topologic", built)
    _holder = weakref.ref(graph)
    return built


def topologic_shortest_path(
    graph: NavGraph,
    start: int,
    end: int,
    weights: Optional[np.ndarray] = None,
    blocked: Optional[np.ndarray] = None,
):
    """Shortest path via ``TGraph.ShortestPath``, returned as a PathResult."""
    from .pathfinding import ENGINE_TOPOLOGICPY, PathResult

    def fail(note: str) -> PathResult:
        return PathResult([], [], math.inf, ENGINE_TOPOLOGICPY, False, note=note)

    if not (0 <= start < graph.node_count) or not (0 <= end < graph.node_count):
        return fail("Endpoint out of range.")
    if start == end:
        return PathResult(
            [start], [graph.points[start].tolist()], 0.0, ENGINE_TOPOLOGICPY, True
        )

    try:
        TGraph = _tgraph()
        topo = build_topologic_graph(graph)
    except TopologicUnavailable as exc:
        return fail(str(exc))
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning("TGraph build failed: %s", exc)
        return fail(f"TGraph build failed: {exc}")

    try:
        result = TGraph.ShortestPath(
            topo,
            int(start),
            int(end),
            edgeKey=LENGTH_KEY,
            returnCost=True,
            silent=True,
            **_cost_options(graph, topo, weights, blocked),
        )
    except Exception as exc:
        logger.warning("TGraph.ShortestPath failed: %s", exc)
        return fail(f"TGraph.ShortestPath failed: {exc}")

    node_ids, cost = _unpack(result)
    valid = [i for i in node_ids if 0 <= i < graph.node_count]
    if len(valid) < 2:
        return fail("TopologicPy found no path.")

    points = [graph.points[i].tolist() for i in valid]
    if cost is None or not math.isfinite(cost):
        cost = sum(math.dist(a, b) for a, b in zip(points, points[1:]))

    return PathResult(
        node_ids=valid,
        points=points,
        cost=float(cost),
        engine=ENGINE_TOPOLOGICPY,
        found=True,
    )


def has_k_shortest_paths() -> bool:
    """Whether the installed TGraph has ``KShortestPaths`` (topologicpy >= 0.9.87)."""
    try:
        return callable(getattr(_tgraph(), "KShortestPaths", None))
    except TopologicUnavailable:
        return False


def topologic_k_shortest_paths(
    graph: NavGraph,
    start: int,
    end: int,
    k: int,
    weights: Optional[np.ndarray] = None,
    blocked: Optional[np.ndarray] = None,
    time_limit: Optional[float] = None,
):
    """``TGraph.KShortestPaths`` as a list of PathResults, or None if it fails.

    Same callbacks as :func:`topologic_shortest_path`, so hazard weighting and
    wall blocking carry over. A time-limited result is a sorted prefix.
    """
    from .pathfinding import ENGINE_TOPOLOGICPY, PathResult

    try:
        TGraph = _tgraph()
        topo = build_topologic_graph(graph)
        result = TGraph.KShortestPaths(
            topo,
            int(start),
            int(end),
            k=int(k),
            edgeKey=LENGTH_KEY,
            timeLimit=time_limit,
            returnCost=True,
            silent=True,
            **_cost_options(graph, topo, weights, blocked),
        )
    except Exception as exc:
        logger.warning("TGraph.KShortestPaths failed: %s", exc)
        return None

    paths = []
    for entry in result or []:
        node_ids, cost = _unpack(entry)
        valid = [i for i in node_ids if 0 <= i < graph.node_count]
        if len(valid) < 2:
            continue
        paths.append(
            PathResult(
                node_ids=valid,
                points=[graph.points[i].tolist() for i in valid],
                cost=float(cost) if cost is not None else math.nan,
                engine=ENGINE_TOPOLOGICPY,
                found=True,
            )
        )
    return paths


def _plain(TGraph) -> dict:
    """ByMeshData without the ontology metadata it adds by default, which
    routing never reads: the build is about four times faster (448 ms to 89 ms
    on a 2,650-node, 17,018-edge graph), and the first one does not load the
    geometry kernel."""
    return {"ontology": False} if _accepts(TGraph.ByMeshData, "ontology") else {}


def _accepts(function, name: str) -> bool:
    """Whether a TopologicPy function takes a keyword argument."""
    try:
        import inspect

        return name in inspect.signature(function).parameters
    except (TypeError, ValueError):
        return False


_EDGE_COSTS_SUPPORTED: Optional[bool] = None


def _supports_edge_costs() -> bool:
    """Whether the installed TGraph routing takes an ``edgeCosts`` array."""
    global _EDGE_COSTS_SUPPORTED
    if _EDGE_COSTS_SUPPORTED is None:
        try:
            import inspect

            TGraph = _tgraph()
            _EDGE_COSTS_SUPPORTED = all(
                "edgeCosts" in inspect.signature(getattr(TGraph, name)).parameters
                for name in ("ShortestPath", "KShortestPaths")
            )
        except Exception:
            _EDGE_COSTS_SUPPORTED = False
    return _EDGE_COSTS_SUPPORTED


def _cost_options(graph: NavGraph, topo, weights: Optional[np.ndarray], blocked: Optional[np.ndarray]) -> dict:
    """Routing cost keyword arguments for TGraph: one array when supported."""
    if _supports_edge_costs() and len(topo._edges) == graph.edge_count:
        if weights is not None and len(weights) == graph.edge_count:
            costs = np.asarray(weights, dtype=float)
        else:
            costs = _edge_lengths(graph)
        if blocked is not None and len(blocked) == graph.edge_count and blocked.any():
            costs = np.where(blocked, np.inf, costs)
        return {"edgeCosts": costs}
    return {
        "edgeCostFunc": _cost_func(graph, weights),
        "edgeFilter": _filter_func(graph, blocked),
    }


def _edge_lengths(graph: NavGraph) -> np.ndarray:
    """Euclidean length per edge, cached on the graph."""
    cached = getattr(graph, "_topologic_lengths", None)
    if cached is None:
        points = graph.points.astype(float)
        cached = np.linalg.norm(points[graph.edges[:, 1]] - points[graph.edges[:, 0]], axis=1)
        object.__setattr__(graph, "_topologic_lengths", cached)
    return cached


def _cost_func(graph: NavGraph, weights: Optional[np.ndarray]):
    # Both callbacks receive a dict whose "index" is the edge's row in
    # NavGraph.edges, so per-edge lookup is exact.
    if weights is None or len(weights) != graph.edge_count:
        return None

    def cost_func(edge, _w=weights):
        index = edge.get("index")
        if isinstance(index, (int, np.integer)) and 0 <= index < len(_w):
            return float(_w[index])
        return 1.0

    return cost_func


def _filter_func(graph: NavGraph, blocked: Optional[np.ndarray]):
    if blocked is None or not blocked.any():
        return None

    def filter_func(edge, _b=blocked):
        index = edge.get("index")
        if isinstance(index, (int, np.integer)) and 0 <= index < len(_b):
            return not bool(_b[index])
        return True

    return filter_func


def _unpack(result) -> Tuple[List[int], Optional[float]]:
    """Normalise ShortestPath's return value.

    With ``returnCost=True`` it yields a tuple whose first element is the list
    of node indices and whose last numeric element is the cost; without it, a
    bare list of indices. Both shapes are accepted so a version bump cannot
    silently break routing.
    """
    if result is None:
        return [], None

    if isinstance(result, (list, tuple)) and result and isinstance(result[0], (list, tuple)):
        indices = [int(i) for i in result[0] if isinstance(i, (int, np.integer))]
        cost = None
        for part in reversed(result[1:]):
            if isinstance(part, (int, float)) and not isinstance(part, bool):
                cost = float(part)
                break
        return indices, cost

    if isinstance(result, (list, tuple)):
        return [int(i) for i in result if isinstance(i, (int, np.integer))], None

    return [], None
