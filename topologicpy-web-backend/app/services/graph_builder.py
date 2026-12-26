"""Turns geometry (or a pre-sampled point cloud) into a stored NavGraph.

This is the seam the Next architecture is built around. The browser already
parsed the IFC into fragments to draw it; asking it to also sample walkable
points costs almost nothing extra there and removes a full triangle-soup
upload plus a Python resampling pass from the critical path.

Both entry points converge on :func:`build_from_points`, so the two request
shapes cannot drift apart in behaviour.
"""
from __future__ import annotations

import base64
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..config import settings
from ..geometry import adjacency as adj
from ..geometry import obstacles
from ..geometry.common import axis_index
from ..geometry.sampling import collapse_columns, decimate, sample_walkable_points
from ..models import GraphOptions, GraphStats, IfcEgressRequest, PointCloudRequest
from ..perf import Timer
from ..store import NavGraph, store


class BuildError(ValueError):
    """Raised when the supplied geometry cannot produce a usable graph."""


def build_from_points(
    floor_points: np.ndarray,
    stair_points: np.ndarray,
    door_points: np.ndarray,
    wall_segments: Sequence[dict],
    options: GraphOptions,
    timer: Optional[Timer] = None,
    mode: str = "ifc",
) -> Tuple[NavGraph, str]:
    """Assemble, index and store a navigation graph."""
    parts: List[np.ndarray] = []
    kind_parts: List[np.ndarray] = []
    for cloud, kind in (
        (stair_points, adj.KIND_STAIR),
        (floor_points, adj.KIND_FLOOR),
        (door_points, adj.KIND_DOOR),
    ):
        if cloud is None or len(cloud) == 0:
            continue
        cloud = np.asarray(cloud, dtype=np.float32).reshape(-1, 3)
        parts.append(cloud)
        kind_parts.append(np.full(len(cloud), kind, dtype=np.int8))

    if not parts:
        raise BuildError("No walkable points were produced from the supplied geometry.")

    points = np.concatenate(parts)
    kinds = np.concatenate(kind_parts)

    # Agent height is applied along the model's own up axis. Classic added it
    # to index 2 unconditionally, which silently pushed points sideways on a
    # y-up model - the default the frontend actually used.
    up = axis_index(options.up_axis)
    if options.agent_height:
        points = points.copy()
        points[:, up] += float(options.agent_height)

    if len(points) > options.max_points:
        # Keep a spatially even subset rather than the first N, which would
        # otherwise favour whichever storey happened to be sampled first.
        keep = np.linspace(0, len(points) - 1, options.max_points).astype(np.int64)
        points, kinds = points[keep], kinds[keep]

    blocked_cells = None
    if options.grid_snap:
        cell = options.grid_cell_size or options.max_edge_floor
        sizes = [cell, cell, cell]
        sizes[up] = min(cell, 0.15)  # a stair tread needs its own vertical cell
        if options.max_edge_floor > 64 * cell:
            raise BuildError("The grid cell is too small for the longest floor link.")
        if options.use_walls and wall_segments:
            # As snap_to_grid rounds them.
            cells = np.round(points * (1.0 / np.asarray(sizes))).astype(np.int64)
            blocked_cells = _blocked_cells_from_segments(
                wall_segments, sizes, options.up_axis, cells.min(axis=0), cells.max(axis=0)
            )
        with _phase(timer, "snap"):
            points, kinds, edges = adj.snap_to_grid(
                points,
                kinds,
                cell_size=cell,
                up_axis=options.up_axis,
                vertical_cell_size=sizes[up],
                max_gap=max(2, int(np.ceil(options.max_edge_floor / cell)) + 1),
                blocked_cells=blocked_cells,
            )
    else:
        if options.decimate > 0:
            with _phase(timer, "decimate"):
                keep_idx = _decimate_index(points, options.decimate)
                points, kinds = points[keep_idx], kinds[keep_idx]
        with _phase(timer, "adjacency"):
            edges = adj.build_adjacency(
                points,
                kinds,
                max_edge_floor=options.max_edge_floor,
                max_edge_stair=options.max_edge_stair,
                up_axis=options.up_axis,
                rectilinear=options.rectilinear,
                max_degree=options.max_degree,
                max_edge_rise=options.max_edge_rise,
            )

    if len(points) > settings.max_graph_nodes:
        raise BuildError(
            f"Graph would have {len(points)} nodes, above the {settings.max_graph_nodes} limit. "
            "Increase the sampling spacing or enable decimation."
        )

    walls = None
    blocked = None
    if options.use_walls and wall_segments and not options.grid_snap:
        with _phase(timer, "walls"):
            walls = obstacles.WallField(wall_segments, up_axis=options.up_axis)
            blocked = obstacles.edge_block_mask(
                points, edges, walls, exempt=np.flatnonzero(kinds == adj.KIND_DOOR)
            )

    graph = NavGraph(
        points=np.ascontiguousarray(points, dtype=np.float32),
        edges=np.ascontiguousarray(edges, dtype=np.int32),
        kinds=np.ascontiguousarray(kinds, dtype=np.int8),
        up_axis=options.up_axis,
        walls=walls,
        blocked=blocked,
        mode=mode,
        # The lift moves every node off the slab; the Navigation cross-check
        # has to undo it to put the two graphs in one frame.
        meta={"agent_height": float(options.agent_height or 0.0)},
    )
    graph_id = store.put(graph)
    return graph, graph_id


def build_from_point_cloud(
    req: PointCloudRequest, timer: Optional[Timer] = None
) -> Tuple[NavGraph, str]:
    """Preferred path: the browser already sampled the walkable surfaces."""
    segments = [
        {
            "segment": (tuple(w.segment[0][:2]), tuple(w.segment[1][:2])),
            "thickness": w.thickness,
            "up_min": w.up_min,
            "up_max": w.up_max,
        }
        for w in req.walls
        if len(w.segment) >= 2 and len(w.segment[0]) >= 2 and len(w.segment[1]) >= 2
    ]
    return build_from_points(
        floor_points=_as_points(req.floor_points),
        stair_points=_as_points(req.stair_points),
        door_points=_as_points(req.door_points),
        wall_segments=segments,
        options=req.options,
        timer=timer,
    )


def build_from_ifc_geometry(
    req: IfcEgressRequest, timer: Optional[Timer] = None
) -> Tuple[NavGraph, str]:
    """Legacy path: sample triangle soup server-side, as Classic did."""
    floors = req.floors or []
    stairs = req.stairs or []
    if not floors and not stairs:
        raise BuildError("No IFC floor or stair geometry provided.")

    up_axis = req.up_axis if req.up_axis in ("x", "y", "z") else "z"
    up = axis_index(up_axis)

    base_spacing = max(req.base_spacing, 0.25)
    stair_spacing = max(base_spacing * 0.3, 0.15)

    # Roof slabs are geometrically walkable but are not floors. Anything within
    # a metre of the model's ceiling is excluded, matching Classic.
    heights = [
        float(np.asarray(g.vertices, dtype=np.float64)[up::3].max())
        for g in (floors + stairs)
        if g.vertices and len(g.vertices) >= 3
    ]
    exclude_above = (max(heights) - 1.0) if heights else None

    with _phase(timer, "sample"):
        stair_points = _sample_group(
            stairs, stair_spacing, 45.0, up_axis, req.max_points, exclude_above
        )
        floor_points = _sample_group(
            floors, base_spacing, 10.0, up_axis, req.max_points, exclude_above
        )
        # Sampling accepts a slab's underside as readily as its top face, so
        # collapse each column onto the surface that is actually walked on.
        # Stairs are left alone; their treads are meant to differ in height.
        if len(floor_points):
            floor_points = collapse_columns(
                floor_points, base_spacing, up_axis=up_axis, gap=0.9
            )

    with _phase(timer, "obstacles"):
        door_points = obstacles.door_positions_from_geometry(req.doors, up_axis)
        wall_segments = (
            obstacles.wall_segments_from_geometry(req.walls, up_axis)
            if req.use_walls and req.walls
            else []
        )

    options = GraphOptions(
        up_axis=up_axis,
        agent_height=req.agent_height,
        max_edge_floor=req.max_edge_floor if req.max_edge_floor is not None else base_spacing * 1.5,
        max_edge_stair=req.max_edge_stair if req.max_edge_stair is not None else 0.4,
        use_walls=req.use_walls,
        rectilinear=req.rectilinear,
        grid_snap=req.grid_snap,
        grid_cell_size=req.grid_cell_size,
        # Triangle sampling duplicates points wherever triangles meet. Voxel
        # decimation at a third of the edge budget removes that without
        # thinning the walkable surface.
        decimate=max(0.05, base_spacing / 3.0),
        max_points=min(req.max_points, settings.max_graph_nodes),
    )

    return build_from_points(
        floor_points=floor_points,
        stair_points=stair_points,
        door_points=door_points,
        wall_segments=wall_segments,
        options=options,
        timer=timer,
    )


def import_graph(req, timer: Optional[Timer] = None) -> Tuple[NavGraph, str]:
    """Store a graph the browser built, after checking it is well formed."""
    # Sizes first, on the encoded text, so an oversized array is never decoded.
    nodes, links = settings.max_graph_nodes, settings.max_graph_edges
    if _b64_bytes(req.nodes_b64) > nodes * 12 or _b64_bytes(req.kinds_b64) > nodes:
        raise BuildError(f"The graph is above the {nodes} node limit.")
    if _b64_bytes(req.edges_b64) > links * 8 or _b64_bytes(req.blocked_b64 or "") > links:
        raise BuildError(f"The graph is above the {links} edge limit.")
    with _phase(timer, "decode"):
        try:
            points = np.frombuffer(base64.b64decode(req.nodes_b64), dtype=np.float32)
            edges = np.frombuffer(base64.b64decode(req.edges_b64), dtype=np.uint32)
            kinds = np.frombuffer(base64.b64decode(req.kinds_b64), dtype=np.uint8)
            blocked = (
                np.frombuffer(base64.b64decode(req.blocked_b64), dtype=np.uint8)
                if req.blocked_b64
                else None
            )
        except (ValueError, TypeError) as exc:
            raise BuildError(f"Could not decode the graph: {exc}") from exc
    if len(points) % 3 or len(edges) % 2:
        raise BuildError("Node and edge arrays have the wrong length.")
    n = len(points) // 3
    if n == 0:
        raise BuildError("The graph has no nodes.")
    if n > settings.max_graph_nodes:
        raise BuildError(f"Graph has {n} nodes, above the {settings.max_graph_nodes} limit.")
    if len(kinds) != n:
        raise BuildError("There must be one kind per node.")
    edges = edges.reshape(-1, 2)
    if len(edges) and int(edges.max()) >= n:
        raise BuildError("An edge refers to a node that does not exist.")
    if blocked is not None and len(blocked) != len(edges):
        raise BuildError("There must be one blocked flag per edge.")
    if not np.all(np.isfinite(points)):
        raise BuildError("Node coordinates must be finite.")

    graph = NavGraph(
        points=np.ascontiguousarray(points.reshape(-1, 3), dtype=np.float32),
        edges=np.ascontiguousarray(edges, dtype=np.int32),
        kinds=np.ascontiguousarray(kinds, dtype=np.int8),
        up_axis=req.up_axis,
        blocked=blocked.astype(bool) if blocked is not None and blocked.any() else None,
        meta={
            "agent_height": float(req.agent_height),
            "spacing": req.spacing,
            "angle_deg": req.angle_deg,
            "wall_segments": int(req.wall_segments),
            "source": "browser-lattice",
        },
    )
    return graph, store.put(graph)


def graph_stats(graph: NavGraph) -> GraphStats:
    count, _, component = graph.components()
    return GraphStats(
        nodes=graph.node_count,
        edges=graph.edge_count,
        floor_nodes=int((graph.kinds == adj.KIND_FLOOR).sum()),
        stair_nodes=int((graph.kinds == adj.KIND_STAIR).sum()),
        door_nodes=int((graph.kinds == adj.KIND_DOOR).sum()),
        wall_segments=len(graph.walls) if graph.walls else int(graph.meta.get("wall_segments", 0)),
        blocked_edges=int(graph.blocked.sum()) if graph.blocked is not None else 0,
        components=count,
        largest_component=int(component.sum()),
    )


def encode_graph(graph: NavGraph) -> Dict[str, str]:
    """Binary-encode node and edge arrays.

    A 20k-node graph is ~2 MB as JSON numbers and ~320 KB as base64 float32,
    and the browser decodes it straight into a typed array with no per-number
    parse. This is the difference between a snappy graph overlay and a
    half-second stall.
    """
    return {
        "nodes_b64": _b64(graph.points.astype(np.float32, copy=False)),
        "edges_b64": _b64(graph.edges.astype(np.uint32, copy=False)),
        "kinds_b64": _b64(graph.kinds.astype(np.uint8, copy=False)),
    }


def legacy_edge_payload(graph: NavGraph, limit: int = 60000) -> Tuple[list, list]:
    """Classic ``edges`` / ``edge_ids`` arrays, for the old frontend."""
    count = min(graph.edge_count, limit)
    edge_list = []
    edge_ids = []
    for i in range(count):
        a, b = int(graph.edges[i, 0]), int(graph.edges[i, 1])
        edge_list.append([graph.points[a].tolist(), graph.points[b].tolist()])
        edge_ids.append([f"ifc_{a}", f"ifc_{b}"])
    return edge_list, edge_ids


# --------------------------------------------------------------------------
# internals


def _b64(array: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(array).tobytes()).decode("ascii")


def _b64_bytes(text: str) -> int:
    """Bytes a base64 text decodes to, without decoding it."""
    return len(text) // 4 * 3 - text[-2:].count("=")


def _as_points(values) -> np.ndarray:
    if not values:
        return np.zeros((0, 3), dtype=np.float32)
    arr = np.asarray(values, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 3)
    if arr.ndim != 2 or arr.shape[1] < 3:
        return np.zeros((0, 3), dtype=np.float32)
    arr = arr[:, :3]
    return arr[np.isfinite(arr).all(axis=1)]


def _sample_group(
    geometries,
    spacing: float,
    max_slope: float,
    up_axis: str,
    budget: int,
    exclude_above: Optional[float],
) -> np.ndarray:
    """Sample a category, preferring upward-facing surfaces.

    If insisting on upward normals yields nothing the model's face winding
    cannot be trusted, so retry accepting either orientation rather than
    returning an empty graph.
    """
    if not geometries:
        return np.zeros((0, 3), dtype=np.float32)

    for require_upward in (True, False):
        per_item = max(64, budget // max(1, len(geometries)))
        chunks = []
        total = 0
        for geom in geometries:
            if total >= budget:
                break
            pts = sample_walkable_points(
                geom.vertices,
                geom.indices,
                geom.normals,
                spacing=spacing,
                max_slope_deg=max_slope,
                up_axis=up_axis,
                max_points=min(per_item, budget - total),
                exclude_above=exclude_above,
                require_upward=require_upward,
            )
            if len(pts):
                chunks.append(pts)
                total += len(pts)
        if chunks:
            return np.concatenate(chunks)

    return np.zeros((0, 3), dtype=np.float32)


def _decimate_index(points: np.ndarray, cell: float) -> np.ndarray:
    keys = np.round(points / cell).astype(np.int64)
    _, first = np.unique(keys, axis=0, return_index=True)
    first.sort()
    return first


#: Most cells a build may rasterise walls into, over all walls.
_MAX_BLOCKED_CELLS = 1_000_000


def _blocked_cells_from_segments(segments, sizes, up_axis, lo_cell, hi_cell):
    """Rasterise wall centrelines onto the snap grid.

    Only cells from ``lo_cell`` to ``hi_cell``, the extent of the points, are
    kept: snapping never looks at a cell outside it. That bounds a wall with
    the default "full height" and one that runs far past the building.
    """
    up = axis_index(up_axis)
    ha, hb = [i for i in range(3) if i != up]
    inv = [1.0 / s if s > 0 else 1.0 for s in sizes]
    blocked = set()
    budget = _MAX_BLOCKED_CELLS
    for wall in segments:
        lo = max(int(round(wall["up_min"] * inv[up])), int(lo_cell[up]))
        hi = min(int(round(wall["up_max"] * inv[up])), int(hi_cell[up]))
        if lo > hi:
            continue
        (x0, y0), (x1, y1) = wall["segment"]
        # The part of the segment over the extent, with a cell to spare.
        span = _clip(
            (x0 * inv[ha], y0 * inv[hb]),
            (x1 * inv[ha], y1 * inv[hb]),
            (int(lo_cell[ha]) - 1, int(lo_cell[hb]) - 1),
            (int(hi_cell[ha]) + 1, int(hi_cell[hb]) + 1),
        )
        if span is None:
            continue
        t0, t1 = span
        steps = int((t1 - t0) * max(abs(x1 - x0) * inv[ha], abs(y1 - y0) * inv[hb])) + 1
        budget -= (steps + 1) * (hi - lo + 1)
        if budget < 0:
            raise BuildError(
                "The walls cover too many grid cells. Use a larger grid cell or fewer walls."
            )
        for t in np.linspace(t0, t1, steps + 1):
            cell = [0, 0, 0]
            cell[ha] = int(round((x0 + (x1 - x0) * t) * inv[ha]))
            cell[hb] = int(round((y0 + (y1 - y0) * t) * inv[hb]))
            for iz in range(lo, hi + 1):
                cell[up] = iz
                blocked.add(tuple(cell))
    return blocked


def _clip(p, q, lo, hi) -> Optional[Tuple[float, float]]:
    """The range of ``t`` for which ``p + t (q - p)`` is inside the box, or None."""
    t0, t1 = 0.0, 1.0
    for a, b, low, high in zip(p, q, lo, hi):
        d = b - a
        if d == 0:
            if not low <= a <= high:
                return None
            continue
        u, v = sorted(((low - a) / d, (high - a) / d))
        t0, t1 = max(t0, u), min(t1, v)
        if t0 > t1:
            return None
    return t0, t1


class _NullPhase:
    def __enter__(self):
        return None

    def __exit__(self, *exc):
        return False


def _phase(timer: Optional[Timer], name: str):
    return timer.phase(name) if timer is not None else _NullPhase()
