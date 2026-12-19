"""The legacy /upload-topology route on TopologicPy 0.9.87+ (PythonOCC kernel)."""
from __future__ import annotations

import json

import pytest


def _post_or_skip(client, payload):
    # The legacy router loads only when TopologicPy imports; without it the route is 404.
    res = client.post("/upload-topology", json=payload)
    if res.status_code == 404:
        pytest.skip("legacy router not loaded")
    return res


def test_empty_export_is_a_bad_request_not_a_server_error(client):
    res = _post_or_skip(client, [])
    assert res.status_code == 400, res.text
    assert "no top-level topology" in res.json()["detail"]


def test_a_topologicpy_export_round_trips_to_the_viewer_contract(client):
    pytest.importorskip("OCC.Core.TopoDS")
    from topologicpy.CellComplex import CellComplex
    from topologicpy.Topology import Topology

    # 2 x 1 x 1 cells: 12 vertices, 20 edges, 11 faces, 2 cells, counted by hand.
    complex_ = CellComplex.Prism(width=2, length=1, height=1, uSides=2, vSides=1, wSides=1)
    records = json.loads(Topology.JSONString(complex_))
    res = _post_or_skip(client, records)
    assert res.status_code == 200, res.text
    contract = res.json()
    assert len(contract["vertices"]) == 12
    assert len(contract["edges"]) == 20
    assert len(contract["faces"]) == 11
    kinds = [record["type"] for record in contract["raw"]]
    assert kinds.count("Cell") == 2
    assert kinds.count("CellComplex") == 1
