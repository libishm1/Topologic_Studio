"""The faster search, conversion and first check give the answers of the plain ones they replace."""
from __future__ import annotations

import heapq
import io
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from app.graphs import alternatives, pathfinding
from app.store import NavGraph

ROOT = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------
# the search


def plain_astar(graph, start, end, weights, blocked):
    """A*, one numpy number at a time: ``(cost, nodes)``, nodes empty without a route."""
    points = graph.points.astype(np.float64)
    goal = points[end]

    def ahead(i):
        d = points[i] - goal
        return math.sqrt(float(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]))

    indptr, neighbours, edge_ids = graph.csr()
    dist = np.full(graph.node_count, math.inf)
    prev = np.full(graph.node_count, -1, dtype=np.int64)
    closed = np.zeros(graph.node_count, dtype=bool)
    dist[start] = 0.0
    heap = [(ahead(start), start)]
    while heap:
        _, node = heapq.heappop(heap)
        if closed[node]:
            continue
        if node == end:
            break
        closed[node] = True
        for k in range(indptr[node], indptr[node + 1]):
            nbr, eid = int(neighbours[k]), int(edge_ids[k])
            if closed[nbr] or (blocked is not None and blocked[eid]):
                continue
            candidate = dist[node] + float(weights[eid])
            if candidate < dist[nbr]:
                dist[nbr] = candidate
                prev[nbr] = node
                heapq.heappush(heap, (candidate + ahead(nbr), nbr))
    if not math.isfinite(dist[end]):
        return math.inf, []
    path = [end]
    while path[-1] != start:
        path.append(int(prev[path[-1]]))
    return float(dist[end]), path[::-1]


def plain_yen(graph, start, end, k, weights, blocked):
    """Yen's search with every link it may not use put in a mask of its own."""
    indptr, neighbours, edge_ids = graph.csr()
    walls = np.zeros(graph.edge_count, dtype=bool) if blocked is None else blocked

    def between(u, v):
        row = slice(indptr[u], indptr[u + 1])
        return edge_ids[row][neighbours[row] == v]

    cost, nodes = plain_astar(graph, start, end, weights, walls)
    accepted = [(nodes, cost)] if nodes else []
    found, seen, count = [], {tuple(nodes)}, 0
    while accepted and len(accepted) < k:
        last, root_cost = accepted[-1][0], 0.0
        for i in range(len(last) - 1):
            root, mask = last[: i + 1], walls.copy()
            for other, _ in accepted:
                if len(other) > i + 1 and other[: i + 1] == root:
                    mask[between(other[i], other[i + 1])] = True
            for node in root[:-1]:
                mask[edge_ids[indptr[node]: indptr[node + 1]]] = True
            spur_cost, spur = plain_astar(graph, last[i], end, weights, mask)
            total = root[:-1] + spur
            if spur and tuple(total) not in seen:
                seen.add(tuple(total))
                heapq.heappush(found, (root_cost + spur_cost, count, total))
                count += 1
            links = between(last[i], last[i + 1])
            root_cost += float(weights[links[int(np.argmin(weights[links]))]])
        if not found:
            break
        cost, _, nodes = heapq.heappop(found)
        accepted.append((nodes, cost))
    return accepted


def made_graph(seed):
    """Nodes on a lattice, where many routes tie, or anywhere; some links double, some blocked."""
    rng = np.random.default_rng(seed)
    n = 60
    points = rng.integers(0, 8, (n, 3)) * (0.5, 0.5, 1.5) if seed % 2 else rng.random((n, 3)) * 10
    edges = rng.integers(0, n, (170, 2))
    edges = edges[edges[:, 0] != edges[:, 1]]
    edges = np.concatenate([edges, edges[:9]])
    graph = NavGraph(points=points.astype(np.float32), edges=edges.astype(np.int32),
                     kinds=np.zeros(n, dtype=np.int8), blocked=rng.random(len(edges)) < 0.15)
    heat = np.full(n, 20.0)
    heat[rng.choice(n, 14, replace=False)] = [*(rng.random(11) * 400), np.inf, np.nan, 20.0]
    return graph, heat, [tuple(int(v) for v in rng.choice(n, 2, replace=False)) for _ in range(8)]


def cases(graph, heat):
    yield graph.edge_lengths.astype(np.float64), None
    yield graph.edge_lengths.astype(np.float64), pathfinding.blocked_mask(graph, True)
    yield pathfinding.hazard_weights(graph, heat, 0.5), pathfinding.blocked_mask(graph, True, heat, 250.0)


@pytest.mark.parametrize("seed", range(12))
def test_routes_and_costs_are_the_same_to_the_last_bit(seed):
    graph, heat, pairs = made_graph(seed)
    for weights, blocked in cases(graph, heat):
        for start, end in pairs:
            got = pathfinding.astar(graph, start, end, weights, blocked)
            assert (got.cost, got.node_ids) == plain_astar(graph, start, end, weights, blocked)
            assert got.points == [graph.points[i].tolist() for i in got.node_ids]
            assert got.found == bool(got.node_ids)


@pytest.mark.parametrize("seed", range(6))
def test_the_next_cheapest_routes_are_the_same_too(seed):
    graph, heat, pairs = made_graph(seed)
    several = 0
    for weights, blocked in cases(graph, heat):
        for start, end in pairs[:3]:
            routes, _ = alternatives._yen(graph, start, end, 5, "fast", weights, blocked, math.inf)
            assert [(r.node_ids, cost) for r, cost in routes] == plain_yen(graph, start, end, 5, weights, blocked)
            several += len(routes) > 1
    assert several, "some pair has more than one route"


def test_a_search_reads_no_numpy_number_one_at_a_time():
    """What made it slow: every link read from three arrays by index."""
    graph, _, pairs = made_graph(0)
    ready = pathfinding.prepare(graph, pairs[0][1])

    class Rows:
        def __init__(self, values):
            self.values = values

        def __getitem__(self, at):
            assert isinstance(at, slice)
            return self.values[at]

    indptr, neighbours, costs, ahead = ready
    assert isinstance(ahead, list)
    got = pathfinding.astar(graph, *pairs[0], ready=(indptr, Rows(neighbours), Rows(costs), ahead))
    assert got.found


# --------------------------------------------------------------------------
# "Process on server"


def test_an_ifc_gives_the_vertices_and_triangles_of_its_shapes(tmp_path):
    ifcopenshell = pytest.importorskip("ifcopenshell")
    pytest.importorskip("ifcopenshell.geom")
    from app.legacy import ifc_contract

    source = tmp_path / "walls.ifc"
    source.write_text(three_walls())
    model = ifcopenshell.open(str(source))
    settings = ifcopenshell.geom.settings()
    settings.set(settings.USE_WORLD_COORDS, True)

    # The plain way: every corner of every triangle, in order.
    corners, faces = {}, []
    for wall in model.by_type("IfcProduct"):
        if not wall.Representation:
            continue
        shape = ifcopenshell.geom.create_shape(settings, wall)
        verts, inds = shape.geometry.verts, shape.geometry.faces
        triangles = []
        for i in range(0, len(inds), 3):
            triangle = [list(verts[3 * v : 3 * v + 3]) for v in inds[i : i + 3]]
            for corner in triangle:
                corners.setdefault(tuple(round(c, 6) for c in corner), corner)
            triangles.append(triangle)
        faces.append(triangles)

    for include_path in (False, True):
        answer = ifc_contract.convert_ifc_to_contract(str(source), include_path=include_path)
        assert [f["triangles"] for f in answer["faces"]] == faces and len(faces) == 3
        assert [v["coordinates"] for v in answer["vertices"]][: len(corners)] == list(corners.values())
        assert [v["uid"] for v in answer["vertices"]] == [f"v{i}" for i in range(len(answer["vertices"]))]
        assert [r["ifc_name"] for r in answer["raw"]] == ["w0", "w1", "w2"]
        # Two walls meet at a corner: its vertices are shared.
        assert len(corners) < 24


def test_the_answer_is_written_as_json_dumps_writes_it():
    from app.legacy import ifc_contract

    answer = {
        "vertices": [{"uid": f"v{i}", "coordinates": [i / 3, -1e-7 * i, 1e22]} for i in range(2 * ifc_contract._BLOCK + 1)],
        "edges": [],
        "faces": [{"type": "Face", "dictionary": {"ifc_name": 'T\u00fcr "\u0628\u0627\u0628"\n', "ifc_guid": None}}],
        "path": {"floors": 2, "unjoined": 0},
    }
    out = io.StringIO()
    ifc_contract._write(answer, out)
    assert out.getvalue() == json.dumps(answer, ensure_ascii=False, separators=(",", ":"))
    with pytest.raises(ValueError):
        ifc_contract._write({"vertices": [math.nan]}, io.StringIO())


def three_walls():
    """Three walls 4 m long and 3 m high; the second begins where the first ends."""
    lines = [
        "ISO-10303-21;",
        "HEADER;FILE_DESCRIPTION((''),'2;1');FILE_NAME('','',(''),(''),'','','');FILE_SCHEMA(('IFC4'));ENDSEC;",
        "DATA;",
        "#1=IFCCARTESIANPOINT((0.,0.,0.));",
        "#2=IFCAXIS2PLACEMENT3D(#1,$,$);",
        "#3=IFCGEOMETRICREPRESENTATIONCONTEXT($,'Model',3,1.E-5,#2,$);",
        "#4=IFCSIUNIT(*,.LENGTHUNIT.,$,.METRE.);",
        "#5=IFCUNITASSIGNMENT((#4));",
        "#6=IFCPROJECT('0YvctVUKr0kugbFTf53O9L',$,'p',$,$,$,$,(#3),#5);",
        "#8=IFCRECTANGLEPROFILEDEF(.AREA.,$,$,4.,0.2);",
        "#9=IFCDIRECTION((0.,0.,1.));",
        "#10=IFCEXTRUDEDAREASOLID(#8,#2,#9,3.);",
        "#11=IFCSHAPEREPRESENTATION(#3,'Body','SweptSolid',(#10));",
        "#12=IFCPRODUCTDEFINITIONSHAPE($,$,(#11));",
    ]
    for i, (x, y) in enumerate(((0.0, 0.0), (4.0, 0.0), (0.1, 7.3))):
        at = 20 + 10 * i
        lines += [
            f"#{at}=IFCCARTESIANPOINT(({x},{y},0.));",
            f"#{at + 1}=IFCAXIS2PLACEMENT3D(#{at},$,$);",
            f"#{at + 2}=IFCLOCALPLACEMENT($,#{at + 1});",
            f"#{at + 3}=IFCWALL('{i + 1}YvctVUKr0kugbFTf53O9L',$,'w{i}',$,$,#{at + 2},#12,$,$);",
        ]
    return "\n".join([*lines, "ENDSEC;", "END-ISO-10303-21;", ""])


# --------------------------------------------------------------------------
# the first question a page asks


def test_the_first_check_loads_neither_reader_nor_kernel():
    """Each takes longer to load than the rest of the answer."""
    pytest.importorskip("topologicpy.TGraph")
    code = (
        "import sys\n"
        "from app.main import _ifcopenshell_version, _topologicpy_info\n"
        "about, reader = _topologicpy_info(), _ifcopenshell_version()\n"
        "loaded = [m for m in ('OCC.Core', 'ifcopenshell') if m in sys.modules]\n"
        "import json; print(json.dumps([about['usable'], reader, loaded]))\n"
    )
    done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True)
    usable, reader, loaded = json.loads(done.stdout.strip().splitlines()[-1])
    assert usable and loaded == []
    try:
        import ifcopenshell
    except ImportError:
        assert reader is None
    else:
        assert reader == ifcopenshell.version
