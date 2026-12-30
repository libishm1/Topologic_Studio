"""The path over a server-processed IFC's floors (app/legacy/stair_path.py), and the route that uses it."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from app.config import settings
from app.legacy.stair_path import floor_paths, stair_between, touching

EXAMPLES = Path(__file__).resolve().parents[2] / "topologicpy-web-frontend" / "public" / "examples"


def floor(z, x0=0.0, x1=30.0, y0=0.0, y1=12.0):
    return {"minx": x0, "maxx": x1, "miny": y0, "maxy": y1, "z": z, "z_min": z - 0.1, "z_max": z + 0.1}


def flight(z_min, z_max, x=5.0, y=2.0, w=1.2, d=3.0):
    return {"minx": x, "maxx": x + w, "miny": y, "maxy": y + d, "z": (z_min + z_max) / 2, "z_min": z_min, "z_max": z_max}


def test_the_path_goes_by_a_stair_and_never_through_the_slab():
    lines, unjoined = floor_paths([floor(0), floor(3)], [flight(0.0, 2.8)])
    assert unjoined == 0 and len(lines) == 1
    points = lines[0]
    assert points[1][:2] == points[2][:2] == (5.6, 3.5), "up at the stair"
    assert points[1][2] < 0.2 and points[2][2] > 2.7


def test_no_stair_no_line_between_the_floors():
    assert floor_paths([floor(0), floor(3)], []) == ([], 1)
    # A stair from the ground to the first floor does not serve the roof.
    lines, unjoined = floor_paths([floor(0), floor(3), floor(6.2)], [flight(0.0, 2.8)])
    assert unjoined == 1
    assert [round(p[2], 2) for p in lines[0]] == [0.1, 0.05, 2.75, 3.1]


def test_two_flights_and_a_landing_are_one_stair_two_stairs_are_two():
    halves = [flight(0.0, 1.5, x=5.0), flight(1.5, 2.9, x=6.4)]
    assert stair_between(halves, floor(0), floor(3)) is not None
    # Apart in plan, neither half reaches both floors.
    assert stair_between([flight(0.0, 1.5, x=2.0), flight(1.5, 2.9, x=20.0)], floor(0), floor(3)) is None
    # Of two whole stairs the nearer to the way is taken, not a point between them.
    near = stair_between([flight(0.0, 2.8, x=1.0), flight(0.0, 2.8, x=16.0)], floor(0), floor(3))
    assert near["cx"] == pytest.approx(16.6)


def test_a_stair_through_several_storeys_is_cut_to_the_two_floors():
    tower = flight(0.0, 8.8)
    found = stair_between([tower], floor(3), floor(6))
    assert (found["z_min"], found["z_max"]) == (3, 6)
    lines, unjoined = floor_paths([floor(0), floor(3), floor(6), floor(9)], [tower])
    assert unjoined == 0 and len(lines[0]) == 10


def test_touching_needs_both_directions():
    a = flight(0, 1, x=0, y=0)
    assert touching(a, flight(0, 1, x=1.5, y=0))
    assert not touching(a, flight(0, 1, x=1.5, y=9))


def _upload(client, name, **query):
    source = EXAMPLES / name
    if not source.exists():
        pytest.skip(f"{name} is not beside the backend here")
    res = client.post("/upload-ifc", params=query, files={"file": (name, source.read_bytes())})
    if res.status_code == 404:
        pytest.skip("legacy router not loaded")
    return res


def test_an_ifc_gives_one_face_per_element_and_a_path_by_its_stairs(client):
    res = _upload(client, "office-two-storey.ifc", include_path=True)
    assert res.status_code == 200, res.text
    body = res.json()
    assert len(body["faces"]) == len(body["raw"]), "one face per element, with all its triangles"
    assert sum(len(f["triangles"]) for f in body["faces"]) == 4928
    assert body["faces"][0]["dictionary"] == body["raw"][0]
    assert body["path"] == {"floors": 2, "unjoined": 0}
    at = {v["uid"]: v["coordinates"] for v in body["vertices"]}
    path = [[at[u] for u in e["vertices"]] for e in body["edges"] if e["dictionary"].get("edgeKind") == "path"]
    rises = [(a, b) for a, b in path if abs(b[2] - a[2]) > 1]
    assert rises and all(a[:2] == b[:2] for a, b in rises), "it rises at the stair only"


def test_a_model_too_big_for_the_server_is_refused_in_words(client, monkeypatch):
    contract = pytest.importorskip("app.legacy.contract")
    monkeypatch.setattr(contract, "settings", replace(settings, max_ifc_triangles=1000))
    res = _upload(client, "office-two-storey.ifc")
    assert res.status_code == 413
    assert "more than 1,000 triangles" in res.json()["detail"] and "browser" in res.json()["detail"]


def test_a_stair_whose_parts_are_generic_elements_is_still_a_stair(client, tmp_path):
    """As ArchiCAD writes them: an IfcStair with no shape, its parts IfcBuildingElementPart."""
    ifcopenshell = pytest.importorskip("ifcopenshell")
    source = EXAMPLES / "office-two-storey.ifc"
    if not source.exists():
        pytest.skip("the example is not beside the backend here")
    model = ifcopenshell.open(str(source))
    flights = model.by_type("IfcStairFlight") or [s for s in model.by_type("IfcStair") if s.Representation]
    assert flights
    for flight_ in flights:
        # One storey up, its shape handed to a part of a stair that has none.
        part = model.create_entity("IfcBuildingElementPart", GlobalId=ifcopenshell.guid.new(), Name="Stahlbeton", ObjectPlacement=flight_.ObjectPlacement, Representation=flight_.Representation)
        whole = model.create_entity("IfcStair", GlobalId=ifcopenshell.guid.new(), Name="Treppe - 001", ObjectPlacement=flight_.ObjectPlacement)
        model.create_entity("IfcRelAggregates", GlobalId=ifcopenshell.guid.new(), RelatingObject=whole, RelatedObjects=[part])
        flight_.Representation = None
    target = tmp_path / "parts.ifc"
    model.write(str(target))
    res = client.post("/upload-ifc", params={"include_path": True}, files={"file": ("parts.ifc", target.read_bytes())})
    if res.status_code == 404:
        pytest.skip("legacy router not loaded")
    assert res.status_code == 200, res.text
    assert res.json()["path"] == {"floors": 2, "unjoined": 0}
