"""What one request may reach and how much work it may ask for."""
from __future__ import annotations

import asyncio
import base64
import dataclasses
import inspect
import time

import numpy as np
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from app.geometry.obstacles import WallField  # noqa: E402
from app.graphs import alternatives, rl  # noqa: E402
from app.main import app  # noqa: E402
from app.routers import ifc, simulation  # noqa: E402
from app.services import graph_builder  # noqa: E402


@pytest.fixture(scope="module")
def client():
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c


def b64(values, dtype):
    return base64.b64encode(np.asarray(values, dtype=dtype).tobytes()).decode()


def small_graph(**changes):
    body = {
        "nodes_b64": b64([[0, 0, 0], [1, 0, 0], [2, 0, 0]], np.float32),
        "edges_b64": b64([[0, 1], [1, 2]], np.uint32),
        "kinds_b64": b64([0, 0, 0], np.uint8),
        "up_axis": "z",
    }
    return {**body, **changes}


@pytest.fixture
def graph_id(client):
    return client.post("/api/ifc/graph/import", json=small_graph()).json()["graph_id"]


def with_settings(monkeypatch, module, **changes):
    monkeypatch.setattr(module, "settings", dataclasses.replace(module.settings, **changes))


class TestAGraphNeedsItsId:
    ENDS = {"start_point": [0, 0, 0], "end_point": [2, 0, 0]}

    @pytest.mark.parametrize("missing", [{}, {"graph_id": None}, {"graph_id": ""}])
    @pytest.mark.parametrize(
        "path, body",
        [
            ("/api/ifc/path", ENDS),
            ("/api/ifc/path/compare", ENDS),
            ("/api/ifc/path/alternatives", ENDS),
            ("/ifc-egress-path", ENDS),
            ("/api/fire/timeline", {"start_point": [0, 0, 0]}),
            ("/api/rl/train", {"start_point": [0, 0, 0], "exit_point": [2, 0, 0]}),
        ],
    )
    def test_post(self, client, graph_id, path, body, missing):
        res = client.post(path, json={**body, **missing})
        assert res.status_code == 400
        assert graph_id not in res.text

    @pytest.mark.parametrize(
        "path", ["/api/fire/stream?start_x=0&start_y=0&start_z=0", "/graph-meta", "/graph-meta?mode=ifc"]
    )
    def test_get(self, client, graph_id, path):
        assert client.get(path).status_code == 400

    def test_navigation_check(self, client, graph_id):
        res = client.post("/api/ifc/navigation-check", files={"file": ("a.ifc", b"x")})
        assert res.status_code == 400
        assert "No navigation graph" in res.json()["detail"]

    def test_with_the_id_it_still_works(self, client, graph_id):
        body = client.post("/api/ifc/path", json={**self.ENDS, "graph_id": graph_id}).json()
        assert body["found"] and body["graph_id"] == graph_id


class TestWalls:
    def test_a_long_wall_costs_nothing_to_store(self):
        field = WallField([{"segment": ((0, 0), (1e5, 1e5)), "up_min": -1e9, "up_max": 1e9}])
        assert len(field) == 1 and field._bins is None

    def test_a_long_diagonal_wall_in_a_request(self, client):
        t0 = time.perf_counter()
        res = client.post(
            "/api/ifc/graph",
            json={
                "floor_points": [[0, 0, 0], [1, 0, 0]],
                "walls": [{"segment": [[0, 0], [100000, 100000]]}],
            },
        )
        assert res.status_code == 200 and time.perf_counter() - t0 < 5

    def test_a_coordinate_that_is_not_finite(self, client):
        raw = '{"floor_points": [[0,0,0],[1,0,0]], "walls": [{"segment": [[0,0],[1e309,1]]}]}'
        res = client.post(
            "/api/ifc/graph", content=raw, headers={"Content-Type": "application/json"}
        )
        assert res.status_code == 422

    def cells(self, walls, hi=(40, 40, 20)):
        return graph_builder._blocked_cells_from_segments(
            walls, [0.5, 0.5, 0.15], "z", np.array([0, 0, 0]), np.array(hi)
        )

    def test_a_full_height_wall_keeps_to_the_points(self):
        wall = {"segment": ((0.0, 5.0), (50.0, 5.0)), "up_min": -1e9, "up_max": 1e9}
        cells = self.cells([wall])
        assert {c[2] for c in cells} == set(range(21))
        assert {c[1] for c in cells} == {10}
        assert set(range(41)) <= {c[0] for c in cells} and len(cells) < 1000

    def test_a_wall_inside_the_extent_is_rasterised_as_before(self):
        x0, y0, x1, y1 = 2.0, 3.0, 11.0, 7.5
        got = self.cells([{"segment": ((x0, y0), (x1, y1)), "up_min": 0.0, "up_max": 0.3}])
        steps = int(max((x1 - x0) * 2, (y1 - y0) * 2)) + 1
        expected = {
            (int(round((x0 + (x1 - x0) * t) * 2)), int(round((y0 + (y1 - y0) * t) * 2)), z)
            for t in np.linspace(0.0, 1.0, steps + 1)
            for z in range(0, 3)
        }
        assert got == expected

    def test_a_wall_outside_the_extent_is_left_out(self):
        assert not self.cells([{"segment": ((500, 500), (600, 500)), "up_min": 0, "up_max": 3}])
        assert not self.cells([{"segment": ((0, 5), (9, 5)), "up_min": 90, "up_max": 99}])

    def test_too_many_cells(self, monkeypatch):
        monkeypatch.setattr(graph_builder, "_MAX_BLOCKED_CELLS", 5000)
        wall = {"segment": ((0.0, 5.0), (50.0, 5.0)), "up_min": -1e9, "up_max": 1e9}
        with pytest.raises(graph_builder.BuildError):
            self.cells([wall] * 20)


class TestSizes:
    def test_separation_has_a_floor(self, client, graph_id):
        body = {"graph_id": graph_id, "start_point": [0, 0, 0], "end_point": [2, 0, 0]}
        for separation, status in ((1e-11, 422), (1e-7, 422), (0.1, 200)):
            res = client.post("/api/ifc/path/alternatives", json={**body, "separation": separation})
            assert res.status_code == status

    def test_samples_are_capped(self):
        line = np.array([[0.0, 0, 0], [1000.0, 0, 0]])
        assert len(alternatives._samples(line, 1e-9)) <= alternatives._MAX_SAMPLES + 2
        assert len(alternatives._samples(line, 0.5)) == 2001

    def test_too_many_edges(self, client, monkeypatch):
        with_settings(monkeypatch, graph_builder, max_graph_edges=1000)
        many = b64(np.tile([[0, 1]], (1001, 1)), np.uint32)
        res = client.post("/api/ifc/graph/import", json=small_graph(edges_b64=many))
        assert res.status_code == 400 and "edge limit" in res.json()["detail"]
        res = client.post(
            "/api/ifc/graph/import",
            json=small_graph(edges_b64=b64(np.tile([[0, 1]], (1000, 1)), np.uint32)),
        )
        assert res.status_code == 200

    def test_too_many_nodes_are_refused_before_decoding(self, client, monkeypatch):
        with_settings(monkeypatch, graph_builder, max_graph_nodes=2)
        monkeypatch.setattr(
            graph_builder.base64, "b64decode", lambda *_: pytest.fail("decoded an oversized graph")
        )
        assert client.post("/api/ifc/graph/import", json=small_graph()).status_code == 400

    def test_json_body(self, client, monkeypatch):
        from app import limits

        with_settings(monkeypatch, limits, max_json_mib=1)
        big = b'{"floor_points": [' + b" " * (2 * 1024 * 1024) + b"]}"
        head = {"Content-Type": "application/json", "Origin": "http://localhost:5173"}
        res = client.post("/api/ifc/graph", content=big, headers=head)
        assert res.status_code == 413
        assert res.headers["access-control-allow-origin"] == "http://localhost:5173"

        def chunks():
            for i in range(0, len(big), 65536):
                yield big[i : i + 65536]

        assert client.post("/api/ifc/graph", content=chunks(), headers=head).status_code == 413

    def test_ifc_upload(self, client, graph_id, monkeypatch):
        from app import limits

        with_settings(monkeypatch, limits, max_upload_mib=0)
        res = client.post(
            "/api/ifc/navigation-check",
            files={"file": ("a.ifc", b"x" * (2 * 1024 * 1024))},
            data={"graph_id": graph_id},
        )
        assert res.status_code == 413

    def test_an_ifc_is_read_no_further_than_the_limit(self, graph_id, monkeypatch):
        with_settings(monkeypatch, ifc, max_upload_mib=1)
        asked = []

        class Spy:
            filename = "a.ifc"

            async def read(self, size=-1):
                asked.append(size)
                return b"x" * size

        with pytest.raises(ifc.HTTPException) as exc:
            asyncio.run(ifc.navigation_check_route(file=Spy(), graph_id=graph_id))
        assert exc.value.status_code == 413 and asked == [1024 * 1024 + 1]


class TestTime:
    def url(self, gid, steps, delay):
        return (
            f"/api/fire/stream?graph_id={gid}&model=temperature&max_steps={steps}"
            f"&delay_ms={delay}&start_x=0&start_y=0&start_z=0"
        )

    def test_a_stream_that_would_run_for_hours(self, client, graph_id):
        assert client.get(self.url(graph_id, 2000, 10000)).status_code == 400

    def test_a_stream_waits_without_a_thread(self):
        assert inspect.isasyncgenfunction(simulation._paced)
        assert "time.sleep" not in inspect.getsource(simulation)

    def test_a_stream_ends_at_the_limit_and_is_counted_out(self, monkeypatch):
        with_settings(monkeypatch, simulation, max_stream_seconds=0.3)
        steps = [e for i in range(20) for e in (str(i), simulation._PAUSE)]

        async def collect():
            return [e async for e in simulation._paced(iter(steps), 0.1)]

        events = asyncio.run(collect())
        assert events[0] == "0" and "longest stream" in events[-1] and len(events) < 10
        assert simulation._streams == 0

    def test_too_many_streams(self, client, graph_id, monkeypatch):
        monkeypatch.setattr(simulation, "_streams", simulation.settings.max_streams)
        assert client.get(self.url(graph_id, 4, 0)).status_code == 503

    def test_training_stops_on_time(self, grid_graph):
        at = grid_graph.meta["index"]
        t0 = time.perf_counter()
        result = rl.q_learning_path(
            grid_graph, at[(0, 0)], at[(11, 11)], ignite_time={at[(0, 11)]: 4000},
            episodes=20000, max_steps=5000, epsilon=1.0, seed=1, time_budget=0.2,
        )
        assert time.perf_counter() - t0 < 2.0
        assert 0 < result.episodes < 20000 and "Training stopped after 0.2 s" in result.note

    def test_training_stops_at_the_table_size(self, grid_graph, monkeypatch):
        monkeypatch.setattr(rl, "MAX_Q_ENTRIES", 1000)
        at = grid_graph.meta["index"]
        result = rl.q_learning_path(
            grid_graph, at[(0, 0)], at[(11, 11)], ignite_time={at[(0, 11)]: 4000},
            episodes=20000, max_steps=500, epsilon=1.0, seed=1,
        )
        assert result.episodes < 20000 and "table size" in result.note


def test_no_credentials_are_allowed_across_origins(client):
    res = client.get("/health", headers={"Origin": "http://localhost:5173"})
    assert res.headers["access-control-allow-origin"] == "http://localhost:5173"
    assert "access-control-allow-credentials" not in res.headers
