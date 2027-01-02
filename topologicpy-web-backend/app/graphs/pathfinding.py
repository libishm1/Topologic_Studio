"""Shortest-path engines.

Two engines, one contract:

``fast``
    A* over the CSR adjacency with a Euclidean heuristic. Admissible because
    every edge weight is at least its Euclidean length, so the result is a
    true optimum, not an approximation. Milliseconds on graphs of this size.

``topologicpy``
    Delegates to ``TGraph.ShortestPath`` (see ``topologic_engine``). Kept
    because it is the semantics the research side of this project reasons
    about, and because ``edgeCostFunc`` / ``edgeFilter`` let hazard
    reweighting reuse a cached graph instead of rebuilding one per recompute.

Wall blocking is a precomputed per-edge boolean on the graph, so neither
engine pays for geometry tests during the search.
"""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np

from ..store import NavGraph

ENGINE_FAST = "fast"
ENGINE_TOPOLOGICPY = "topologicpy"
ENGINES = (ENGINE_FAST, ENGINE_TOPOLOGICPY)


@dataclass
class PathResult:
    node_ids: List[int]
    points: List[List[float]]
    cost: float
    engine: str
    found: bool
    fallback_from: Optional[str] = None
    note: Optional[str] = None

    @property
    def length(self) -> float:
        total = 0.0
        for a, b in zip(self.points, self.points[1:]):
            total += math.dist(a, b)
        return total


def hazard_weights(
    graph: NavGraph,
    temperatures: Optional[np.ndarray],
    alpha: float,
    ambient: float = 20.0,
    span: float = 100.0,
) -> np.ndarray:
    """Per-edge traversal cost: ``length * (1 + alpha * normalised_hazard)``.

    Hazard is the mean endpoint temperature mapped onto 0..1 across
    ``ambient .. ambient + span`` degrees, matching the classic formulation so
    numbers stay comparable between the two lines.
    """
    lengths = graph.edge_lengths.astype(np.float64)
    if temperatures is None or alpha <= 0 or graph.edge_count == 0:
        return lengths
    avg = 0.5 * (temperatures[graph.edges[:, 0]] + temperatures[graph.edges[:, 1]])
    # NaN temperatures count as ambient (the browser maps them to 0).
    normalised = np.nan_to_num(np.clip((avg - ambient) / span, 0.0, None), nan=0.0, posinf=np.inf)
    return lengths * (1.0 + alpha * normalised)


def blocked_mask(
    graph: NavGraph,
    use_walls: bool,
    temperatures: Optional[np.ndarray] = None,
    lethality_threshold: Optional[float] = None,
) -> Optional[np.ndarray]:
    """Combine wall blocking and lethal-temperature blocking into one mask."""
    mask = None
    if use_walls and graph.blocked is not None and graph.blocked.any():
        mask = graph.blocked.copy()
    if (
        lethality_threshold is not None
        and temperatures is not None
        and graph.edge_count
    ):
        # By the hotter end, as the browser (src/core/fire.js).
        hotter = np.fmax(temperatures[graph.edges[:, 0]], temperatures[graph.edges[:, 1]])
        lethal = hotter > lethality_threshold
        mask = lethal if mask is None else (mask | lethal)
    return mask


def shortest_path(
    graph: NavGraph,
    start: int,
    end: int,
    engine: str = ENGINE_FAST,
    weights: Optional[np.ndarray] = None,
    blocked: Optional[np.ndarray] = None,
    allow_fallback: bool = True,
) -> PathResult:
    """Find a path, falling back to the fast engine if TopologicPy cannot."""
    engine = engine if engine in ENGINES else ENGINE_FAST

    if engine == ENGINE_TOPOLOGICPY:
        from .topologic_engine import topologic_shortest_path

        result = topologic_shortest_path(graph, start, end, weights, blocked)
        if result.found or not allow_fallback:
            return result
        fast = astar(graph, start, end, weights, blocked)
        fast.fallback_from = ENGINE_TOPOLOGICPY
        fast.note = result.note or "TopologicPy engine returned no path."
        return fast

    return astar(graph, start, end, weights, blocked)


def prepare(
    graph: NavGraph,
    end: int,
    weights: Optional[np.ndarray] = None,
    blocked: Optional[np.ndarray] = None,
) -> tuple:
    """What every search for ``end`` on these weights needs: the CSR rows, the
    cost of each directed link (infinite where blocked, so that it is never
    taken) and each node's straight-line distance to ``end``.

    The heuristic must never exceed the true remaining cost. Hazard weighting
    only ever scales a length up, so straight-line distance stays admissible.
    """
    indptr, neighbours, edge_ids = graph.csr()
    costs = graph.edge_lengths.astype(np.float64) if weights is None else weights
    if blocked is not None:
        costs = np.where(blocked, math.inf, costs)
    points = graph.points.astype(np.float64, copy=False)
    dx, dy, dz = (points - points[end]).T
    return indptr, neighbours, costs[edge_ids], np.sqrt(dx * dx + dy * dy + dz * dz).tolist()


def astar(
    graph: NavGraph,
    start: int,
    end: int,
    weights: Optional[np.ndarray] = None,
    blocked: Optional[np.ndarray] = None,
    ready: Optional[tuple] = None,
    shut: Sequence[int] = (),
    not_first: Sequence[int] = (),
) -> PathResult:
    """A* with a Euclidean heuristic over the CSR adjacency.

    ``ready`` is :func:`prepare`'s answer for this ``end``, weights and blocked
    links, for a caller that searches many times. The route enters no node of
    ``shut`` and does not leave ``start`` for one of ``not_first``.
    """
    n = graph.node_count
    if not (0 <= start < n) or not (0 <= end < n):
        return PathResult([], [], math.inf, ENGINE_FAST, False, note="Endpoint out of range.")
    if start == end:
        return PathResult([start], [graph.points[start].tolist()], 0.0, ENGINE_FAST, True)

    # Plain lists and floats in the loop: reading a numpy array one number at a
    # time costs more than the search itself.
    indptr, neighbours, costs, ahead = ready or prepare(graph, end, weights, blocked)
    dist = [math.inf] * n
    prev = [-1] * n
    closed = bytearray(n)
    dist[start] = 0.0
    for node in shut:
        closed[node] = 1

    heap: List[tuple] = [(ahead[start], start)]
    while heap:
        node = heapq.heappop(heap)[1]
        if closed[node]:
            continue
        if node == end:
            break
        closed[node] = 1
        base = dist[node]
        lo, hi = indptr[node], indptr[node + 1]
        for nbr, cost in zip(neighbours[lo:hi].tolist(), costs[lo:hi].tolist()):
            candidate = base + cost
            if candidate < dist[nbr] and not closed[nbr] and not (node == start and nbr in not_first):
                dist[nbr] = candidate
                prev[nbr] = node
                heapq.heappush(heap, (candidate + ahead[nbr], nbr))

    if not math.isfinite(dist[end]):
        return PathResult([], [], math.inf, ENGINE_FAST, False, note="No route between the two points.")

    path: List[int] = [end]
    cursor = end
    while cursor != start:
        cursor = prev[cursor]
        if cursor < 0:
            return PathResult([], [], math.inf, ENGINE_FAST, False, note="Path reconstruction failed.")
        path.append(cursor)
    path.reverse()

    return PathResult(
        node_ids=path,
        points=graph.points[path].tolist(),
        cost=dist[end],
        engine=ENGINE_FAST,
        found=True,
    )


def reachable_from(
    graph: NavGraph, start: int, blocked: Optional[np.ndarray] = None
) -> np.ndarray:
    """Boolean mask of nodes reachable from ``start`` (BFS over CSR)."""
    n = graph.node_count
    seen = np.zeros(n, dtype=bool)
    if not (0 <= start < n):
        return seen
    indptr, neighbours, edge_ids = graph.csr()
    seen[start] = True
    frontier = [start]
    while frontier:
        nxt: List[int] = []
        for node in frontier:
            for k in range(indptr[node], indptr[node + 1]):
                if blocked is not None and blocked[int(edge_ids[k])]:
                    continue
                nbr = int(neighbours[k])
                if not seen[nbr]:
                    seen[nbr] = True
                    nxt.append(nbr)
        frontier = nxt
    return seen


def largest_component(graph: NavGraph) -> np.ndarray:
    """Boolean mask of the biggest connected component.

    Sampling noise routinely leaves a handful of orphan points floating off
    the model. Snapping a pick to one of those is the classic "no path found"
    complaint, so endpoint resolution restricts itself to this component.
    Cached on the graph; see :meth:`NavGraph.components`.
    """
    return graph.components()[2]


def routable_mask(graph: NavGraph, min_nodes: int = 8) -> np.ndarray:
    """Nodes in any component big enough to be a real part of the building.

    Snapping only into the largest component was right while k-nearest links
    joined almost everything. The lattice keeps separate dwellings separate
    (the Duplex is two equal halves), and snapping a pick in the second
    dwelling into the first put start and exit side by side: a 0.5 m "route".
    Fragments are still avoided. The limit does not grow with the model: at 1 %
    of a large one it was a whole room, so a pick in a room cut off from the
    rest was moved through its wall. The browser uses the same rule
    (src/core/route.js, MIN_PART).
    """
    count, labels, largest = graph.components()
    if count <= 1:
        return largest
    sizes = np.bincount(labels, minlength=count)
    big = sizes >= min_nodes
    return big[labels] if big.any() else largest


def same_part(graph: NavGraph, a: int, b: int) -> bool:
    _, labels, _ = graph.components()
    return bool(labels[a] == labels[b])


def resolve_endpoint(
    graph: NavGraph,
    point: Optional[Sequence[float]],
    node_id: Optional[str] = None,
    restrict: Optional[np.ndarray] = None,
    max_distance: Optional[float] = None,
) -> Optional[int]:
    """Turn a picked 3D point (or a legacy ``ifc_N`` id) into a node index."""
    if node_id:
        index = _parse_node_id(node_id)
        if index is not None and 0 <= index < graph.node_count:
            return index
    if point is None or len(point) < 3:
        return None
    query = np.asarray(point[:3], dtype=np.float64)
    if not np.all(np.isfinite(query)):
        return None

    if restrict is not None and restrict.any() and not restrict.all():
        # A point on a node is that node, however small its part (route.js snap).
        on = graph.nearest(query, max_distance=0.001)
        if on is not None:
            return on
        candidates = np.flatnonzero(restrict)
        d = np.linalg.norm(graph.points[candidates] - query, axis=1)
        best = int(candidates[int(np.argmin(d))])
        if max_distance is not None and float(d.min()) > max_distance:
            return None
        return best

    return graph.nearest(query, max_distance=max_distance)


def _parse_node_id(node_id: str) -> Optional[int]:
    if not isinstance(node_id, str):
        return None
    raw = node_id[4:] if node_id.startswith("ifc_") else node_id
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None
