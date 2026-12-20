"""The legacy export's one-pass parents and native triangles give the answers
of the per-topology calls they replace."""
import pytest

pytest.importorskip("topologicpy")

from topologicpy.Cell import Cell  # noqa: E402
from topologicpy.CellComplex import CellComplex  # noqa: E402
from topologicpy.Cluster import Cluster  # noqa: E402
from topologicpy.Dictionary import Dictionary  # noqa: E402
from topologicpy.Edge import Edge  # noqa: E402
from topologicpy.Face import Face  # noqa: E402
from topologicpy.Topology import Topology  # noqa: E402
from topologicpy.Vertex import Vertex  # noqa: E402
from topologicpy.Wire import Wire  # noqa: E402

from app.legacy import contract  # noqa: E402

LEVELS = contract._LEVELS
GETTERS = {
    "vertex": Topology.Vertices, "edge": Topology.Edges, "wire": Topology.Wires,
    "face": Topology.Faces, "shell": Topology.Shells, "cell": Topology.Cells,
    "cellComplex": Topology.CellComplexes,
}


def _models():
    try:
        yield Cluster.ByTopologies([CellComplex.Prism(width=4, length=4, height=4, uSides=2, vSides=2, wSides=2)])
        # Two separate cells sharing a face: SuperTopologies matches by coordinates.
        yield Cluster.ByTopologies([Cell.Prism(), Topology.Translate(Cell.Prism(), 1, 0, 0)])
        yield Cluster.ByTopologies([
            Cell.Prism(), Topology.Translate(Cell.Prism(), 5, 0, 0),
            Topology.Translate(Face.Rectangle(), 0, 5, 0),
            Edge.ByVertices(Vertex.ByCoordinates(9, 9, 0), Vertex.ByCoordinates(9, 9, 3)),
            Vertex.ByCoordinates(-5, -5, -5),
        ])
    except Exception as exc:  # pragma: no cover - geometry kernel missing
        pytest.skip(f"TopologicPy geometry unavailable: {exc}")


def _with_uids(cluster):
    members = {level: GETTERS[level](cluster) or [] for level in LEVELS}
    for level, items in members.items():
        for i, t in enumerate(items):
            Topology.SetDictionary(t, Dictionary.ByKeysValues(["uid"], [f"{level}{i}"]))
    return members


@pytest.mark.parametrize("index", range(3))
def test_parent_uids_match_super_topologies(index):
    cluster = list(_models())[index]
    members = _with_uids(cluster)
    parents = contract._parent_uids(members)
    for h, high in enumerate(LEVELS):
        for low in LEVELS[:h]:
            for t in members[low]:
                uid = Dictionary.ValueAtKey(Topology.Dictionary(t), "uid")
                expected = [Dictionary.ValueAtKey(Topology.Dictionary(s), "uid")
                            for s in Topology.SuperTopologies(t, hostTopology=cluster, topologyType=high)]
                assert parents[low][high].get(uid, []) == expected, (low, high, uid)


def _canonical(triangles):
    out = []
    for t in triangles:
        t = [tuple(p) for p in t]
        k = t.index(min(t))
        out.append(tuple(t[k:] + t[:k]))  # same winding, any starting corner
    return sorted(out)


def _faces():
    try:
        faces = list(Topology.Faces(CellComplex.Prism(uSides=2, vSides=2, wSides=1)))
        faces += list(Topology.Faces(Cell.Cylinder()))
        faces.append(Face.ByWires(Wire.Rectangle(width=4, length=4), [Wire.Rectangle(width=1, length=1)]))
        faces.append(Face.ByVertices([Vertex.ByCoordinates(0, 0, 0), Vertex.ByCoordinates(1, 0, 0),
                                      Vertex.ByCoordinates(0, 1, 0)]))
        return faces
    except Exception as exc:  # pragma: no cover
        pytest.skip(f"TopologicPy geometry unavailable: {exc}")


def test_triangle_coordinates_match_face_triangulate():
    for face in _faces():
        expected = [[Vertex.Coordinates(v) for v in Topology.Vertices(t)] for t in Face.Triangulate(face)]
        assert _canonical(contract._triangle_coordinates(face)) == _canonical(expected)
