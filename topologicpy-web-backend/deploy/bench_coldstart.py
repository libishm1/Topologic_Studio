"""Boot-to-answer timing of Topologic Studio's real FastAPI app, in one fresh process.

Measures, in order:
  boot           import app.main (FastAPI, routers, TopologicPy imports the app makes at import)
  warmup         optional (WARMUP=1): one tiny TopologicPy geometry call, as a host's boot hook would run it
  import_graph   POST /api/ifc/graph/import with an N x N lattice (default 52 x 51 = 2,652 nodes, Studio's egress size)
  path_fast_1/2  POST /api/ifc/path, engine "fast" (Studio's own A*), first and second call
  path_tp_1/2    POST /api/ifc/path, engine "topologicpy" (TGraph), first and second call
Prints one JSON line. Run it under wsl/studio_conditions.sh to apply a host's CPU and memory.

    python deploy/bench_coldstart.py .        (from topologicpy-web-backend)
"""
import base64
import json
import os
import sys
import time

backend = sys.argv[1]
sys.path.insert(0, backend)
os.chdir(backend)
NX, NY = int(os.environ.get("NX", 52)), int(os.environ.get("NY", 51))
out = {"nodes": NX * NY}

t = time.perf_counter()
from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402

client = TestClient(app)
out["boot_s"] = round(time.perf_counter() - t, 3)

if os.environ.get("WARMUP") == "1":
    t = time.perf_counter()
    from topologicpy.CellComplex import CellComplex

    CellComplex.Prism(width=1, length=1, height=1, uSides=1, vSides=1, wSides=1)
    out["warmup_s"] = round(time.perf_counter() - t, 3)

import numpy as np  # noqa: E402

pts = np.array([[i * 0.5, j * 0.5, 0.0] for j in range(NY) for i in range(NX)], np.float32)
edges = []
for j in range(NY):
    for i in range(NX):
        n = j * NX + i
        if i < NX - 1:
            edges.append([n, n + 1])
        if j < NY - 1:
            edges.append([n, n + NX])
enc = lambda a: base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()  # noqa: E731
payload = {"nodes_b64": enc(pts), "edges_b64": enc(np.array(edges, np.uint32)),
           "kinds_b64": enc(np.zeros(len(pts), np.uint8)), "blocked_b64": enc(np.zeros(len(edges), np.uint8)),
           "up_axis": "z", "agent_height": 0.0}
t = time.perf_counter()
res = client.post("/api/ifc/graph/import", json=payload)
out["import_graph_s"] = round(time.perf_counter() - t, 3)
assert res.status_code == 200, res.text
gid = res.json()["graph_id"]
out["edges"] = res.json()["stats"]["edges"]

route = {"graph_id": gid, "start_id": "0", "end_id": str(NX * NY - 1), "use_walls": True}
for engine, key in (("fast", "path_fast"), ("topologicpy", "path_tp")):
    for k in (1, 2):
        t = time.perf_counter()
        r = client.post("/api/ifc/path", json={**route, "engine": engine})
        out[f"{key}_{k}_s"] = round(time.perf_counter() - t, 3)
        assert r.status_code == 200, r.text
        body = r.json()
        out[f"{key}_engine"] = body.get("engine")
        out[f"{key}_cost"] = round(float(body.get("cost") or body.get("length") or -1), 4)
for engine, key in (("fast", "yen5_fast"), ("topologicpy", "yen5_tp")):
    t = time.perf_counter()
    r = client.post("/api/ifc/path/alternatives", json={**route, "engine": engine, "method": "yen", "k": 5})
    out[f"{key}_s"] = round(time.perf_counter() - t, 3)
    assert r.status_code == 200, r.text
    routes = r.json().get("routes") or r.json().get("paths") or []
    out[f"{key}_costs"] = [round(float(x.get("cost", -1)), 4) for x in routes]
health = client.get("/health").json()
out["health_usable"] = health.get("usable", health.get("topologicpy", {}).get("usable") if isinstance(health.get("topologicpy"), dict) else None)
# Legacy export: a 3 x 3 x 3 CellComplex, exported as TopologicPy JSON, through Studio's /upload-topology.
from topologicpy.CellComplex import CellComplex  # noqa: E402
from topologicpy.Topology import Topology  # noqa: E402

records = json.loads(Topology.JSONString(CellComplex.Prism(width=3, length=3, height=3, uSides=3, vSides=3, wSides=3)))
t = time.perf_counter()
r = TestClient(app, raise_server_exceptions=False).post("/upload-topology", json=records)
out["legacy_export_27_cells_s"] = round(time.perf_counter() - t, 3)
out["legacy_export_status"] = r.status_code
out["empty_upload_status"] = TestClient(app, raise_server_exceptions=False).post("/upload-topology", json=[]).status_code
print(json.dumps(out, default=str))
