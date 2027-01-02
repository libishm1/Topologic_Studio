"""One visitor's request never takes the server away from the others.

The hosted server has 512 MB, a tenth of a processor and one process that
holds every visitor's graph.
"""
from __future__ import annotations

import asyncio
import base64
import dataclasses
import json
import os
import tempfile
import threading
import time
import tracemalloc
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import limits
from app.config import Settings
from app.graphs import alternatives, navigation_check, pathfinding, topologic_engine
from app.main import app
from app.routers import ifc, simulation
from app.store import NavGraph

ORIGIN = "http://localhost:5173"
ENDS = {"start_point": [0, 0, 0], "end_point": [2, 0, 0]}
MIB = 2**20

#: One wall. {place} is its placement and {shape} what its body holds.
WALL = """ISO-10303-21;
HEADER;FILE_DESCRIPTION((''),'2;1');FILE_NAME('','',(''),(''),'','','');FILE_SCHEMA(('IFC4'));ENDSEC;
DATA;
#1=IFCCARTESIANPOINT((0.,0.,0.));
#2=IFCAXIS2PLACEMENT3D(#1,$,$);
#3=IFCGEOMETRICREPRESENTATIONCONTEXT($,'Model',3,1.E-5,#2,$);
#4=IFCSIUNIT(*,.LENGTHUNIT.,$,.METRE.);
#5=IFCUNITASSIGNMENT((#4));
#6=IFCPROJECT('0YvctVUKr0kugbFTf53O9L',$,'p',$,$,$,$,(#3),#5);
#7=IFCLOCALPLACEMENT({place},#2);
#8=IFCRECTANGLEPROFILEDEF(.AREA.,$,$,4.,0.2);
#9=IFCDIRECTION((0.,0.,1.));
#10=IFCEXTRUDEDAREASOLID(#8,#2,#9,3.);
#11=IFCSHAPEREPRESENTATION(#3,'Body',{shape});
#12=IFCPRODUCTDEFINITIONSHAPE($,$,(#11));
#13=IFCWALL('1YvctVUKr0kugbFTf53O9L',$,'w',$,$,#7,#12,$,$);
#14=IFCREPRESENTATIONMAP(#2,#11);
#15=IFCCARTESIANTRANSFORMATIONOPERATOR3D($,$,#1,$,$);
#16=IFCMAPPEDITEM(#14,#15);
ENDSEC;
END-ISO-10303-21;
"""
SOUND = WALL.format(place="$", shape="'SweptSolid',(#10)")
LOOPS = {
    "a placement that is its own parent": WALL.format(place="#7", shape="'SweptSolid',(#10)"),
    "a shape that maps itself": WALL.format(place="$", shape="'MappedRepresentation',(#16)"),
}


@pytest.fixture(scope="module")
def client():
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c


def b64(values, dtype):
    return base64.b64encode(np.asarray(values, dtype=dtype).tobytes()).decode()


@pytest.fixture
def graph_id(client):
    body = {
        "nodes_b64": b64([[0, 0, 0], [1, 0, 0], [2, 0, 0]], np.float32),
        "edges_b64": b64([[0, 1], [1, 2]], np.uint32),
        "kinds_b64": b64([0, 0, 0], np.uint8),
        "up_axis": "z",
    }
    return client.post("/api/ifc/graph/import", json=body).json()["graph_id"]


def with_settings(monkeypatch, module, **changes):
    monkeypatch.setattr(module, "settings", dataclasses.replace(module.settings, **changes))


def plate(n, step=0.5):
    """An n x n lattice, z up."""
    at = np.arange(n * n).reshape(n, n)
    x, y = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    points = np.stack([x.ravel() * step, y.ravel() * step, np.zeros(n * n)], axis=1)
    edges = np.concatenate([
        np.stack([at[:-1].ravel(), at[1:].ravel()], axis=1),
        np.stack([at[:, :-1].ravel(), at[:, 1:].ravel()], axis=1),
    ])
    return NavGraph(points=points.astype(np.float32), edges=edges.astype(np.int32), kinds=np.zeros(n * n, dtype=np.int8))


class TestAnIfcIsReadInItsOwnProcess:
    @pytest.fixture(autouse=True)
    def reader(self, client):
        pytest.importorskip("ifcopenshell")
        if not app.state.legacy_available:
            pytest.skip("legacy router not loaded")

    @staticmethod
    def send(client, text, **query):
        return client.post("/upload-ifc", params=query, files={"file": ("a.ifc", text.encode())}, headers={"Origin": ORIGIN})

    @pytest.mark.parametrize("loop", LOOPS)
    def test_a_file_the_reader_cannot_survive_ends_only_its_request(self, client, graph_id, monkeypatch, loop):
        from app.legacy import ifc_process

        # A build of the reader that goes round for ever is stopped on time.
        with_settings(monkeypatch, ifc_process, max_ifc_seconds=30.0)
        res = self.send(client, LOOPS[loop])
        assert res.status_code in (413, 422), res.text
        assert "stopped" in res.json()["detail"] and res.headers["access-control-allow-origin"] == ORIGIN
        assert client.post("/api/ifc/path", json={**ENDS, "graph_id": graph_id}).status_code == 200
        assert self.send(client, SOUND).status_code == 200, "the next file is read"

    def test_an_upload_takes_no_place_from_a_visitors_graph(self, client, graph_id):
        for _ in range(limits.settings.graph_cache_size):
            assert self.send(client, SOUND).status_code == 200
        assert client.post("/api/ifc/path", json={**ENDS, "graph_id": graph_id}).status_code == 200

    def test_no_file_is_left_behind(self, client, monkeypatch, tmp_path):
        monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
        body = self.send(client, SOUND, include_path=True).json()
        assert len(body["faces"]) == 1 and len(body["vertices"]) == 8
        self.send(client, LOOPS["a placement that is its own parent"])
        assert self.send(client, "").status_code == 400
        assert self.send(client, "not an IFC").status_code == 422
        assert list(tmp_path.iterdir()) == []

    def test_the_answer_goes_with_a_reader_that_leaves(self, tmp_path):
        from app.legacy import ifc_process

        told = tmp_path / "a.json"
        told.write_text("{}")

        async def gone(_message):
            raise OSError("the client has left")

        async def silent():
            await asyncio.sleep(3600)

        with pytest.raises(OSError):
            asyncio.run(ifc_process.Answer(told)({"type": "http", "method": "POST", "headers": []}, silent, gone))
        assert not told.exists()

    def test_it_is_stopped_past_its_time(self, client, monkeypatch):
        from app.legacy import ifc_process

        with_settings(monkeypatch, ifc_process, max_ifc_seconds=0.0)
        monkeypatch.setattr(ifc_process, "_LOOK", 0.01)
        res = self.send(client, SOUND)
        assert res.status_code == 422 and "took more than 0 s" in res.json()["detail"]
        assert not limits.heavy.locked()

    def test_it_is_stopped_past_its_memory(self, client, monkeypatch):
        from app.legacy import ifc_process

        monkeypatch.setattr(ifc_process, "_LOOK", 0.01)
        monkeypatch.setattr(ifc_process, "_resident_mib", lambda pid: 400.0)
        res = self.send(client, SOUND)
        assert res.status_code == 413 and "took more than 300 MB" in res.json()["detail"]

    def test_the_memory_of_a_process_is_read_where_the_system_tells_it(self):
        from app.legacy import ifc_process

        held = ifc_process._resident_mib(os.getpid())
        assert 10 < held < 4000 if os.path.exists("/proc/self/statm") else held == 0

    def test_an_error_of_our_own_is_not_blamed_on_the_file(self, client, monkeypatch):
        from app.legacy import ifc_process

        for code, status, words in (
            (1, 500, "could not convert"),
            (-11, 422, "may be damaged"),
            # Ended by the system, which does that when the memory runs out.
            (-9, 413, "ran out of memory"),
        ):
            monkeypatch.setattr(ifc_process, "_run", lambda command, code=code: code)
            res = self.send(client, SOUND)
            assert res.status_code == status and words in res.json()["detail"]


class TestSizes:
    def test_the_defaults_fit_the_hosted_server(self, monkeypatch):
        for name in ("MAX_UPLOAD_MIB", "MAX_JSON_MIB", "MAX_TOPOLOGY_MIB", "MAX_IFC_TRIANGLES"):
            monkeypatch.delenv(name, raising=False)
        s = Settings()
        assert (s.max_upload_mib, s.max_json_mib, s.max_topology_mib, s.max_ifc_triangles) == (15, 8, 4, 100_000)
        # The largest graph the page may import, as base64 of floats and indices.
        assert (s.max_graph_nodes * 13 + s.max_graph_edges * 9) * 4 / 3 < s.max_json_mib * MIB

    def test_json_is_limited_on_every_route(self):
        s = limits.settings
        for path in ("/ifc-egress-graph", "/api/ifc/graph", "/upload-ifc"):
            assert limits.body_limit(path, "application/json") == s.max_json_mib * MIB
        assert limits.body_limit("/upload-topology", "application/json") == s.max_topology_mib * MIB
        assert limits.body_limit("/upload-ifc", "multipart/form-data; boundary=x") > s.max_upload_mib * MIB

    def test_a_file_over_the_limit_is_refused_in_words(self, client, graph_id):
        big = b" " * ((limits.settings.max_upload_mib + 1) * MIB)
        for path, data in (("/api/ifc/navigation-check", {"graph_id": graph_id}), ("/upload-ifc", {})):
            res = client.post(path, files={"file": ("a.ifc", big)}, data=data)
            if res.status_code == 404:
                continue  # No legacy router here.
            assert res.status_code == 413 and f"{limits.settings.max_upload_mib} MiB" in res.json()["detail"]

    def test_the_page_is_told_the_limits(self, client):
        told = client.get("/api/capabilities").json()["limits"]
        assert told["max_upload_mib"] == limits.settings.max_upload_mib
        assert told["max_topology_mib"] == limits.settings.max_topology_mib


class TestMemoryKept:
    def test_one_stored_graph_holds_a_topologicpy_graph(self):
        pytest.importorskip("topologicpy.TGraph")
        first, second = plate(6), plate(7)
        built = topologic_engine.build_topologic_graph(first)
        topologic_engine.build_topologic_graph(second)
        assert first._topologic is None and second._topologic is not None
        # A request still on the first keeps its own; the next one builds it again.
        assert len(built._vertices) == 36
        for graph in (first, second):
            result = pathfinding.shortest_path(graph, 0, graph.node_count - 1, engine="topologicpy")
            assert result.found and result.engine == "topologicpy"
        assert first._topologic is None and second._topologic is not None

    def test_a_check_keeps_one_graph_and_for_a_while(self, monkeypatch):
        monkeypatch.setattr(navigation_check, "_KEEP", 0.05)
        for spacing in (0.5, 1.0):
            navigation_check._keep(("file", spacing), SimpleNamespace())
        assert navigation_check._last[0] == ("file", 1.0)
        until = time.monotonic() + 5
        while navigation_check._last is not None and time.monotonic() < until:
            time.sleep(0.02)
        assert navigation_check._last is None

    def test_large_work_starts_with_nothing_kept(self, client):
        pytest.importorskip("ifcopenshell")
        pytest.importorskip("topologicpy.TGraph")
        if not app.state.legacy_available:
            pytest.skip("legacy router not loaded")
        graph = plate(6)
        topologic_engine.build_topologic_graph(graph)
        navigation_check._keep(("file", 0.5), SimpleNamespace())
        assert client.post("/upload-ifc", files={"file": ("a.ifc", SOUND.encode())}).status_code == 200
        assert graph._topologic is None and navigation_check._last is None

    def test_an_export_starts_with_nothing_kept_either(self, client, monkeypatch):
        if not app.state.legacy_available:
            pytest.skip("legacy router not loaded")
        from app.legacy import contract

        graph = plate(6)
        topologic_engine.build_topologic_graph(graph)
        navigation_check._keep(("file", 0.5), SimpleNamespace())
        kept = []

        def read(payload):
            kept.append((graph._topologic, navigation_check._last))
            return {}

        monkeypatch.setattr(contract, "_export_contract", read)
        assert client.post("/upload-topology", json=[{"type": "Vertex"}]).status_code == 200
        assert kept == [(None, None)]


class TestTheServerAnswers:
    def test_health_answers_while_checks_wait(self, client, graph_id):
        """More checks than there are worker threads (40), while one builds."""
        pytest.importorskip("topologicpy.Navigation")
        client.get("/health")
        statuses, health = [], []

        def check():
            res = client.post("/api/ifc/navigation-check", files={"file": ("a.ifc", b"x")}, data={"graph_id": graph_id})
            statuses.append((res.status_code, res.headers.get("retry-after")))

        threads = [threading.Thread(target=check, daemon=True) for _ in range(45)]
        asked = threading.Thread(target=lambda: health.append(client.get("/health").status_code), daemon=True)
        with navigation_check._lock:
            for thread in threads:
                thread.start()
            until = time.monotonic() + 3
            while len(statuses) < 45 and time.monotonic() < until:
                time.sleep(0.05)
            asked.start()
            asked.join(4)
            in_time = list(health)
        for thread in [*threads, asked]:
            thread.join(60)
        assert in_time == [200]
        assert statuses == [(503, "60")] * 45

    def test_a_check_that_meets_another_at_the_lock_says_so_too(self, monkeypatch):
        pytest.importorskip("topologicpy.Navigation")
        monkeypatch.setattr(navigation_check, "HEAVY_WAIT", 0.01)
        with navigation_check._lock, pytest.raises(navigation_check.NavigationBusy):
            navigation_check.navigation_graph(b"x", 0.5)

    def test_one_large_model_at_a_time(self, client, monkeypatch):
        if not app.state.legacy_available:
            pytest.skip("legacy router not loaded")
        monkeypatch.setattr(limits, "HEAVY_WAIT", 0.01)
        with limits.heavy:
            for res in (
                client.post("/upload-ifc", files={"file": ("a.ifc", SOUND.encode())}),
                client.post("/upload-topology", json=[{"type": "Vertex"}]),
            ):
                assert res.status_code == 503 and "busy with another model" in res.json()["detail"]
            # A contract made elsewhere is only handed back.
            assert client.post("/upload-topology", json={"vertices": [], "faces": []}).status_code == 200

    def test_an_unexpected_error_is_answered_inside_cors(self, client, graph_id, monkeypatch):
        def fails(*_, **__):
            raise RuntimeError("something native")

        monkeypatch.setattr(ifc.pathfinding, "shortest_path", fails)
        res = client.post("/api/ifc/path", json={**ENDS, "graph_id": graph_id}, headers={"Origin": ORIGIN})
        assert res.status_code == 500 and res.headers.get("access-control-allow-origin") == ORIGIN
        assert res.json()["detail"] == "The server could not process this request."


class TestStreams:
    def test_a_stream_without_pauses_ends_at_the_limit_too(self, monkeypatch):
        with_settings(monkeypatch, simulation, max_stream_seconds=0.2)

        async def collect():
            out = []
            async for event in simulation._paced(iter(lambda: "x", None), 0.0):
                out.append(event)
                if len(out) > 200_000:
                    break
            return out

        assert "longest stream" in asyncio.run(collect())[-1]

    def test_places_are_taken_when_streams_are_asked_for(self, client, graph_id, monkeypatch):
        """Asked together, before any of them has begun to send."""
        with_settings(monkeypatch, simulation, max_streams=2)
        monkeypatch.setattr(simulation, "_streams", 0)
        ask = {"graph_id": graph_id, "start_x": 0.0, "start_y": 0.0, "start_z": 0.0, "max_steps": 2, "delay_ms": 0,
               "path_recompute_interval": 5, "path_alpha": 0.5}
        taken = 0
        for _ in range(4):
            try:
                simulation.fire_stream(**ask)
                taken += 1
            except simulation.HTTPException as exc:
                assert exc.status_code == 503
        assert taken == 2

    def test_a_stream_gives_its_place_back(self, client, graph_id, monkeypatch):
        monkeypatch.setattr(simulation, "_streams", 0)
        res = client.get(f"/api/fire/stream?graph_id={graph_id}&max_steps=2&delay_ms=0&start_x=0&start_y=0&start_z=0")
        assert res.status_code == 200 and '"done"' in res.text
        assert simulation._streams == 0

    def test_a_reader_that_stops_gives_its_place_back(self, monkeypatch):
        # 0.1 s in all: the answer is cut 5 s past the limit.
        with_settings(monkeypatch, simulation, max_stream_seconds=-4.9)
        monkeypatch.setattr(simulation, "_streams", 1)

        async def events():
            yield "x"

        async def stuck(_message):
            await asyncio.sleep(3600)

        async def silent():
            await asyncio.sleep(3600)

        stream = simulation._FireStream(events(), media_type="text/event-stream")
        scope = {"type": "http", "asgi": {"spec_version": "2.4"}}
        asyncio.run(asyncio.wait_for(stream(scope, silent, stuck), 5))
        assert simulation._streams == 0


class TestAlternatives:
    @pytest.mark.parametrize("separation", [0.1, 0.5, 1.0, 1.5, 7.3, 20.0])
    def test_the_links_near_a_route_are_the_same(self, separation, monkeypatch):
        from scipy.spatial import cKDTree

        monkeypatch.setattr(alternatives, "_WIDE", 0.0)
        graph = plate(30)
        ends = graph.points[graph.edges].astype(np.float64)
        midpoints = ends.mean(axis=1)
        for seed in range(4):
            # On the lattice, where many links lie at the separation exactly, and off it.
            samples = np.random.default_rng(seed).integers(0, 58, (25, 3)) * (0.25, 0.25, 0.0) + 0.1 * (seed % 2)
            want = sorted(set().union(*cKDTree(midpoints).query_ball_point(samples, r=separation)))
            assert alternatives._links_near(midpoints, separation)(samples).tolist() == want

    def test_a_wide_separation_takes_little_memory(self):
        graph = plate(81)
        graph.csr()
        tracemalloc.start()
        try:
            found, _ = alternatives.alternative_routes(graph, 0, graph.node_count - 1, k=3, separation=20.0, time_budget=60)
            peak = tracemalloc.get_traced_memory()[1] / MIB
        finally:
            tracemalloc.stop()
        assert found and found[0].cost == pytest.approx(80.0)
        assert peak < 12, f"{peak:.0f} MB"


class TestTheCrossCheckRoute:
    @pytest.mark.parametrize("ours, told", [(None, True), ([[0.0, 0, 0], [2.0, 0, 0]], False), ([[0.0, 0, 0]], False)])
    def test_it_says_when_only_the_other_graph_has_a_route(self, ours, told):
        TGraph = pytest.importorskip("topologicpy.TGraph").TGraph
        graph = plate(5)
        edges = graph.edges.tolist()
        nav = SimpleNamespace(edges=graph.edges, tgraph=TGraph.ByMeshData(graph.points.tolist(), edges))
        view = graph.points.astype(np.float64)
        route = navigation_check._route(nav, view, ours, [0, 0, 0], [2, 0, 0])
        assert route["found"] and route["navigation_length"] == pytest.approx(2.0)
        note = route["note"] or ""
        assert ("Our graph has no route" in note and "2.0 m" in note) if told else not note
        json.dumps(route, allow_nan=False)
