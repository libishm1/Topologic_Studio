"""Legacy TopologicPy JSON-contract endpoints, moved verbatim from Classic.

This is the ``/upload-topology`` and ``/upload-ifc`` workflow that predates the
IFC egress pipeline. It is carried across unchanged on purpose: it is not on
the performance-critical path, it is the part of the app most entangled with
TopologicPy's own JSON contract, and rewriting it at the same time as the
viewer would have made regressions impossible to attribute.

The edits versus Classic: the hard-coded ``sys.path.append`` to a developer's
machine is gone, the FastAPI routes are on an ``APIRouter``, and ``/upload-ifc``
writes one face per product, takes the stairs from ``stair_path`` and reads the
file in a process of its own (``ifc_contract``, ``ifc_process``).
"""
from __future__ import annotations

import json
import math
import tempfile
from collections import defaultdict
from typing import Any, Dict, List, Optional, Union

from fastapi import APIRouter, Body, File, HTTPException, UploadFile
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from topologicpy.Cluster import Cluster
from topologicpy.Color import Color
from topologicpy.Dictionary import Dictionary
from topologicpy.Edge import Edge
from topologicpy.Face import Face
from topologicpy.Shell import Shell
from topologicpy.Topology import Topology
from topologicpy.Vertex import Vertex
from topologicpy.Wire import Wire

from ..config import settings
from ..graphs import navigation_check, topologic_engine
from ..limits import heavy, heavy_work, server_busy
from . import ifc_process

router = APIRouter()

class RawTopologyItem(BaseModel):
    type: str
    uid: str
    dictionary: Dict[str, Any] = {}
    apertures: List[Any] = []
    coordinates: Optional[List[float]] = None  # Vertex
    vertices: Optional[List[str]] = None       # Edge
    edges: Optional[List[str]] = None          # Wire
    wires: Optional[List[str]] = None          # Face
    faces: Optional[List[str]] = None          # Shell
    shells: Optional[List[str]] = None         # Cell
    cells: Optional[List[str]] = None          # CellComplex

class ProcessedVertex(BaseModel):
    uid: str
    x: float
    y: float
    z: float
    dictionary: Dict[str, Any]

class ProcessedFace(BaseModel):
    uid: str
    triangles: List[List[List[float]]]  # [[[x,y,z], ...], ...]
    dictionary: Dict[str, Any]

class ParentsMap(BaseModel):
    # parents[uuid] = {"Cluster": ..., "CellComplex": ..., ...}
    parents: Dict[str, Dict[str, Optional[str]]]

class UploadResponse(BaseModel):
    vertices: List[ProcessedVertex]
    faces: List[ProcessedFace]
    parents: ParentsMap
    raw: List[Dict[str, Any]]  # pass-through for sidebar details

LEVELS = [
    "Cluster",
    "CellComplex",
    "Cell",
    "Shell",
    "Face",
    "Wire",
    "Edge",
    "Vertex",
]

_LEVELS = ("vertex", "edge", "wire", "face", "shell", "cell", "cellComplex")
_KEY_TOLERANCE = 0.0001


def _vertex_key(v):
    """A vertex's coordinates rounded to 1e-4, as TopologicPy keys vertices."""
    try:
        coords = (float(v.x), float(v.y), float(v.z))
    except (AttributeError, TypeError, ValueError):
        coords = tuple(float(c) for c in Vertex.Coordinates(v, mantissa=15))
    if not all(math.isfinite(c) for c in coords):
        return None
    return tuple(round(c / _KEY_TOLERANCE) * _KEY_TOLERANCE for c in coords)


def _parent_uids(members):
    """For every topology, the uids of the topologies that contain it, by level.

    members maps each level to the cluster's topologies of that level, in
    cluster order, with uids set. On a cluster, Topology.SuperTopologies
    counts a container when its vertices include all of the topology's (by
    coordinates rounded to 1e-4), in cluster order. This applies the same rule
    to every topology at once, with each topology's vertices read once,
    instead of one SuperTopologies call per topology and container level.
    """
    keys, uids = {}, {}
    for level in _LEVELS:
        keys[level] = [{_vertex_key(v) for v in (Topology.Vertices(t) or [])} - {None} for t in members[level]]
        uids[level] = [Dictionary.ValueAtKey(Topology.Dictionary(t), "uid") for t in members[level]]

    parents = {low: {high: {} for high in _LEVELS} for low in _LEVELS}
    for h, high in enumerate(_LEVELS):
        positions_by_key = {}
        for position, key_set in enumerate(keys[high]):
            for key in key_set:
                positions_by_key.setdefault(key, []).append(position)
        for low in _LEVELS[:h]:
            found = parents[low][high]
            for key_set, low_uid in zip(keys[low], uids[low]):
                if not key_set:
                    continue
                rarest = min((positions_by_key.get(key, []) for key in key_set), key=len)
                found[low_uid] = [uids[high][p] for p in sorted(rarest) if key_set <= keys[high][p]]
    return parents


def _triangle_coordinates(face):
    """The vertex coordinates of each triangle of a face.

    Face.Triangulate meshes the face and then builds every triangle as a Face
    and all of them into a Shell, only for the coordinates to be read back.
    The backend's triangulation data holds the same triangles, with the same
    coordinates and winding; only the order of the triangles of a face with
    more than four vertices can differ. Face.Triangulate remains the fallback.
    """
    try:
        from topologicpy.Core import Core

        data = Core.InstanceCall(face, "TriangulateDataNative", 0.0001)
        record = data[0] if isinstance(data, list) and len(data) == 1 else None
        if isinstance(record, dict):
            if record.get("keep_source"):
                return [[Vertex.Coordinates(v) for v in Topology.Vertices(face)]]
            triangles = record.get("triangles") or []
            if triangles and all(len(t) == 3 for t in triangles):
                return [[[float(c) for c in point] for point in t] for t in triangles]
    except Exception:
        pass
    return [[Vertex.Coordinates(v) for v in Topology.Vertices(t)] for t in Face.Triangulate(face) or []]


def json_by_cluster(cluster):
    import json
    j_vertices = []
    j_edges = []
    j_wires = []
    j_faces = []
    j_shells = []
    j_cells = []
    j_cellComplexes = []
    vertices = Topology.Vertices(cluster)
    edges = Topology.Edges(cluster)
    wires = Topology.Wires(cluster)
    faces = Topology.Faces(cluster)
    shells = Topology.Shells(cluster)
    cells = Topology.Cells(cluster)
    cellComplexes = Topology.CellComplexes(cluster)

    for i, t in enumerate(vertices):
        t_d = Topology.Dictionary(t)
        t_d = Dictionary.SetValueAtKey(t_d, "uid", "v"+str(i))
        t = Topology.SetDictionary(t, t_d)
    for i, t in enumerate(edges):
        t_d = Topology.Dictionary(t)
        t_d = Dictionary.SetValueAtKey(t_d, "uid", "e"+str(i))
        t = Topology.SetDictionary(t, t_d)
    for i, t in enumerate(wires):
        t_d = Topology.Dictionary(t)
        t_d = Dictionary.SetValueAtKey(t_d, "uid", "w"+str(i))
        t = Topology.SetDictionary(t, t_d)
    for i, t in enumerate(faces):
        t_d = Topology.Dictionary(t)
        t_d = Dictionary.SetValueAtKey(t_d, "uid", "f"+str(i))
        t = Topology.SetDictionary(t, t_d)
    for i, t in enumerate(shells):
        t_d = Topology.Dictionary(t)
        t_d = Dictionary.SetValueAtKey(t_d, "uid", "s"+str(i))
        t = Topology.SetDictionary(t, t_d)
    for i, t in enumerate(cells):
        t_d = Topology.Dictionary(t)
        t_d = Dictionary.SetValueAtKey(t_d, "uid", "c"+str(i))
        t = Topology.SetDictionary(t, t_d)
    for i, t in enumerate(cellComplexes):
        t_d = Topology.Dictionary(t)
        t_d = Dictionary.SetValueAtKey(t_d, "uid", "x"+str(i))
        t = Topology.SetDictionary(t, t_d)

    parents = _parent_uids({
        "vertex": vertices, "edge": edges, "wire": wires, "face": faces,
        "shell": shells, "cell": cells, "cellComplex": cellComplexes,
    })


    for i, v in enumerate(vertices):
        uid = "v"+str(i)
        coords = Vertex.Coordinates(v, mantissa=4)
        t_d = Topology.Dictionary(v)
        t_d = Dictionary.SetValuesAtKeys(t_d, ["type", "uid"], ["Vertex", uid])
        v = Topology.SetDictionary(v, t_d)
        py_d = Dictionary.PythonDictionary(t_d)
        p_edges = parents["vertex"]["edge"].get(uid, [])
        p_wires = parents["vertex"]["wire"].get(uid, [])
        p_faces = parents["vertex"]["face"].get(uid, [])
        p_shells = parents["vertex"]["shell"].get(uid, [])
        p_cells = parents["vertex"]["cell"].get(uid, [])
        p_cellComplexes = parents["vertex"]["cellComplex"].get(uid, [])
        final_dic = {
            "type": "Vertex",
            "uid": uid,
            "coordinates": coords,
            "dictionary": py_d,
            "parents": {
                "vertices": [],
                "edges": p_edges,
                "wires": p_wires,
                "faces": p_faces,
                "shells": p_shells,
                "cells": p_cells,
                "cellComplexes": p_cellComplexes
            }
        }
        j_vertices.append(final_dic)
    
    for i, e in enumerate(edges):
        uid = "e"+str(i)
        v_uids = [Dictionary.ValueAtKey(Topology.Dictionary(v), "uid") for v in Topology.Vertices(e)]
        t_d = Topology.Dictionary(e)
        t_d = Dictionary.SetValuesAtKeys(t_d, ["type", "uid", "vertices"], ["Edge", uid, v_uids])
        e = Topology.SetDictionary(e, t_d)
        py_d = Dictionary.PythonDictionary(t_d)
        p_wires = parents["edge"]["wire"].get(uid, [])
        p_faces = parents["edge"]["face"].get(uid, [])
        p_shells = parents["edge"]["shell"].get(uid, [])
        p_cells = parents["edge"]["cell"].get(uid, [])
        p_cellComplexes = parents["edge"]["cellComplex"].get(uid, [])
        final_dic = {
            "type": "Edge",
            "uid": uid,
            "vertices": v_uids,
            "dictionary": py_d,
            "parents": {
                "vertices": [],
                "edges": [],
                "wires": p_wires,
                "faces": p_faces,
                "shells": p_shells,
                "cells": p_cells,
                "cellComplexes": p_cellComplexes
            }
        }
        j_edges.append(final_dic)

    for i, w in enumerate(wires):
        uid = "w"+str(i)
        e_uids = [Dictionary.ValueAtKey(Topology.Dictionary(e), "uid") for e in Topology.Edges(w)]
        t_d = Topology.Dictionary(w)
        t_d = Dictionary.SetValuesAtKeys(t_d, ["type", "uid", "edges"], ["Wire", uid, e_uids])
        w = Topology.SetDictionary(w, t_d)
        py_d = Dictionary.PythonDictionary(t_d)
        p_faces = parents["wire"]["face"].get(uid, [])
        p_shells = parents["wire"]["shell"].get(uid, [])
        p_cells = parents["wire"]["cell"].get(uid, [])
        p_cellComplexes = parents["wire"]["cellComplex"].get(uid, [])
        final_dic = {
            "type": "Wire",
            "uid": uid,
            "edges": e_uids,
            "dictionary": py_d,
            "parents": {
                "vertices": [],
                "edges": [],
                "wires": [],
                "faces": p_faces,
                "shells": p_shells,
                "cells": p_cells,
                "cellComplexes": p_cellComplexes
            }
        }
        j_wires.append(final_dic)
    for i, f in enumerate(faces):
        tri_coords = _triangle_coordinates(f)
        uid = "f"+str(i)
        t_d = Topology.Dictionary(f)
        w_uids = [Dictionary.ValueAtKey(Topology.Dictionary(w), "uid") for w in Topology.Wires(f)]
        opacity = Dictionary.ValueAtKey(t_d, "opacity", 0.4)
        color = Dictionary.ValueAtKey(t_d, "color", "white")
        color = Color.AnyToHex(color)
        color = color.lower()
        t_d = Dictionary.SetValuesAtKeys(t_d, ["type", "uid", "color", "wires"], ["Face", uid, color, w_uids])
        f = Topology.SetDictionary(f, t_d)
        py_d = Dictionary.PythonDictionary(t_d)
        p_shells = parents["face"]["shell"].get(uid, [])
        p_cells = parents["face"]["cell"].get(uid, [])
        p_cellComplexes = parents["face"]["cellComplex"].get(uid, [])
        final_dic = {
            "type": "Face",
            "uuid": uid,
            "triangles": tri_coords,
            "wires": w_uids,
            "color": color,
            "opacity": opacity,
            "dictionary": py_d,
            "parents": {
                "vertices": [],
                "edges": [],
                "wires": [],
                "faces": [],
                "shells": p_shells,
                "cells": p_cells,
                "cellComplexes": p_cellComplexes
            }
        }
        j_faces.append(final_dic)
    
    for i, s in enumerate(shells):
        uid = "s"+str(i)
        f_uids = [Dictionary.ValueAtKey(Topology.Dictionary(f), "uid") for f in Topology.Faces(s)]
        t_d = Topology.Dictionary(s)
        t_d = Dictionary.SetValuesAtKeys(t_d, ["type", "uid", "faces"], ["Shell", uid, f_uids])
        s = Topology.SetDictionary(s, t_d)
        py_d = Dictionary.PythonDictionary(t_d)
        p_cells = parents["shell"]["cell"].get(uid, [])
        p_cellComplexes = parents["shell"]["cellComplex"].get(uid, [])
        final_dic = {
            "type": "Shell",
            "uid": uid,
            "faces": f_uids,
            "dictionary": py_d,
            "parents": {
                "vertices": [],
                "edges": [],
                "wires": [],
                "faces": [],
                "shells": [],
                "cells": p_cells,
                "cellComplexes": p_cellComplexes
            }
        }
        j_shells.append(final_dic)

    for i, c in enumerate(cells):
        uid = "c"+str(i)
        s_uids = [Dictionary.ValueAtKey(Topology.Dictionary(s), "uid") for s in Topology.Shells(c)]
        t_d = Topology.Dictionary(c)
        t_d = Dictionary.SetValuesAtKeys(t_d, ["type", "uid", "shells"], ["Cell", uid, s_uids])
        c = Topology.SetDictionary(c, t_d)
        py_d = Dictionary.PythonDictionary(t_d)
        p_cellComplexes = parents["cell"]["cellComplex"].get(uid, [])
        final_dic = {
            "type": "Cell",
            "uid": uid,
            "shells": s_uids,
            "dictionary": py_d,
            "parents": {
                "vertices": [],
                "edges": [],
                "wires": [],
                "faces": [],
                "shells": [],
                "cells": [],
                "cellComplexes": p_cellComplexes
            }
        }
        j_cells.append(final_dic)
    
    for i, x in enumerate(cellComplexes):
        uid = "x"+str(i)
        c_uids = [Dictionary.ValueAtKey(Topology.Dictionary(c), "uid") for c in Topology.Cells(x)]
        t_d = Topology.Dictionary(x)
        t_d = Dictionary.SetValuesAtKeys(t_d, ["type", "uid", "cells"], ["CellComplex", uid, c_uids])
        x = Topology.SetDictionary(x, t_d)
        py_d = Dictionary.PythonDictionary(t_d)
        final_dic = {
            "type": "CellComplex",
            "uid": uid,
            "cells": c_uids,
            "dictionary": py_d,
            "parents": {
                "vertices": [],
                "edges": [],
                "wires": [],
                "faces": [],
                "shells": [],
                "cells": [],
                "cellComplexes": []
            }
        }
        j_cellComplexes.append(final_dic)
    raw = j_vertices+j_edges+j_wires+j_faces+j_shells+j_cells+j_cellComplexes
    return_dic = {
        "vertices": j_vertices,
        "edges": j_edges,
        "faces": j_faces,
        "raw": raw
        }
    return return_dic


@router.post("/upload-topology")
def upload_topology(payload: Union[List[Any], dict] = Body(...)):
    """
    Accept either:
    - a pre-converted viewer contract dict (has vertices/faces keys)
    - the original TopologicPy JSON export (list of dicts)
    Anything else is rejected with a helpful error instead of 500s.
    """
    # Already in viewer contract form
    if isinstance(payload, dict) and "vertices" in payload and "faces" in payload:
        return payload

    # Clearly not a TopologicPy export (e.g., Blender/Sverchok graph JSON)
    if isinstance(payload, dict) and "export_version" in payload and "main_tree" in payload:
        raise HTTPException(
            status_code=400,
            detail=(
                "Unsupported JSON format: looks like a Blender/Sverchok graph. "
                "Please upload a TopologicPy topology export or a pre-converted viewer contract."
            ),
        )

    if not isinstance(payload, list):
        raise HTTPException(
            status_code=400,
            detail="Unsupported JSON format: expected a list of TopologicPy topology dictionaries.",
        )

    # One at a time: it runs on the geometry kernel, which is not known to be
    # thread-safe, and takes some 50 times the size of the export in memory.
    with heavy_work():
        navigation_check.forget()
        topologic_engine.forget()
        return _export_contract(payload)


def _export_contract(payload):
    try:
        topologies = Topology.ByJSONDictionary(
            jsonDictionary=payload,
            tolerance=0.0001,
            silent=False,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=422,
            detail=f"Failed to parse TopologicPy JSON: {exc}",
        )

    # An empty export, or one with no top-level topology, used to reach
    # json_by_cluster with None and answer 500.
    if not topologies:
        raise HTTPException(
            status_code=400,
            detail="The TopologicPy JSON export contains no top-level topology.",
        )
    cluster = Cluster.ByTopologies(topologies)
    if cluster is None:
        raise HTTPException(
            status_code=400,
            detail="The TopologicPy JSON export could not be combined into one cluster.",
        )
    contract = json_by_cluster(cluster)
    return contract

# @app.post("/upload-topology")
# async def upload_topology(payload: dict):
#     import json
#     # payload is your original TopologicPy JSON
#     topologies = Topology.ByJSONDictionary(jsonDictionary = payload, tolerance = 0.0001, silent = False)
#     cluster = Cluster.ByTopologies(topologies)
#     result = json_by_cluster(cluster)
#     print(result[:100])
#     return result

# @app.post("/upload-topology", response_model=UploadResponse)
# def upload_topology(items: List[RawTopologyItem]):
#     by_uuid: Dict[str, RawTopologyItem] = {item.uuid: item for item in items}

#     # --- Coordinates for vertices ---
#     vertex_coords: Dict[str, List[float]] = {}
#     processed_vertices: List[ProcessedVertex] = []
#     for item in items:
#         if item.type == "Vertex" and item.coordinates:
#             x, y, z = item.coordinates
#             vertex_coords[item.uuid] = [x, y, z]
#             processed_vertices.append(
#                 ProcessedVertex(
#                     uuid=item.uuid,
#                     x=x,
#                     y=y,
#                     z=z,
#                     dictionary=item.dictionary or {},
#                 )
#             )

#     # --- Build basic parent maps (one level at a time) ---
#     parent_face_to_shell: Dict[str, str] = {}
#     parent_shell_to_cell: Dict[str, str] = {}
#     parent_cell_to_cc: Dict[str, str] = {}
#     parent_wire_to_face: Dict[str, str] = {}
#     parent_edge_to_wire: Dict[str, str] = {}
#     parent_vertex_to_edge: Dict[str, str] = {}
#     cluster_of: Dict[str, str] = {}

#     # cluster from dictionary["__cluster__"]
#     for item in items:
#         cl_id = item.dictionary.get("__cluster__")
#         if cl_id:
#             cluster_of[item.uuid] = cl_id

#     # Shell -> faces
#     for item in items:
#         if item.type == "Shell" and item.faces:
#             for f_uuid in item.faces:
#                 parent_face_to_shell[f_uuid] = item.uuid

#     # Cell -> shells
#     for item in items:
#         if item.type == "Cell" and item.shells:
#             for s_uuid in item.shells:
#                 parent_shell_to_cell[s_uuid] = item.uuid

#     # CellComplex -> cells
#     for item in items:
#         if item.type == "CellComplex" and item.cells:
#             for c_uuid in item.cells:
#                 parent_cell_to_cc[c_uuid] = item.uuid

#     # Face -> wires
#     for item in items:
#         if item.type == "Face" and item.wires:
#             for w_uuid in item.wires:
#                 parent_wire_to_face[w_uuid] = item.uuid

#     # Wire -> edges
#     for item in items:
#         if item.type == "Wire" and item.edges:
#             for e_uuid in item.edges:
#                 parent_edge_to_wire[e_uuid] = item.uuid

#     # Edge -> vertices
#     for item in items:
#         if item.type == "Edge" and item.vertices:
#             v0, v1 = item.vertices
#             parent_vertex_to_edge[v0] = item.uuid
#             parent_vertex_to_edge[v1] = item.uuid

#     # --- Build a unified parents map for each uuid ---
#     parents: Dict[str, Dict[str, Optional[str]]] = {
#         uuid: {lvl: None for lvl in LEVELS} for uuid in by_uuid.keys()
#     }

#     # Fill direct parents
#     for f_uuid, s_uuid in parent_face_to_shell.items():
#         parents[f_uuid]["Shell"] = s_uuid
#     for s_uuid, c_uuid in parent_shell_to_cell.items():
#         parents[s_uuid]["Cell"] = c_uuid
#     for c_uuid, cc_uuid in parent_cell_to_cc.items():
#         parents[c_uuid]["CellComplex"] = cc_uuid
#     for w_uuid, f_uuid in parent_wire_to_face.items():
#         parents[w_uuid]["Face"] = f_uuid
#     for e_uuid, w_uuid in parent_edge_to_wire.items():
#         parents[e_uuid]["Wire"] = w_uuid
#     for v_uuid, e_uuid in parent_vertex_to_edge.items():
#         parents[v_uuid]["Edge"] = e_uuid
#     for uuid, cl_id in cluster_of.items():
#         parents[uuid]["Cluster"] = cl_id

#     # Self as own level
#     for uuid, item in by_uuid.items():
#         typ = item.type
#         if typ in LEVELS:
#             parents[uuid][typ] = uuid
#         # Cluster ids themselves: treat id string as "Cluster" root
#         cl_id = item.dictionary.get("__cluster__")
#         if cl_id:
#             # create entry for cluster id if not present
#             if cl_id not in parents:
#                 parents[cl_id] = {lvl: None for lvl in LEVELS}
#                 parents[cl_id]["Cluster"] = cl_id

#     # --- Faces -> triangles (outer wire only, no holes yet) ---
#     processed_faces: List[ProcessedFace] = []

#     def wire_vertices_order(wire_uuid: str) -> List[List[float]]:
#         wire = by_uuid.get(wire_uuid)
#         if not wire or not wire.edges:
#             return []
#         edges = [by_uuid[eid] for eid in wire.edges if eid in by_uuid]

#         # assume edges list already describes loop; walk them
#         if not edges:
#             return []
#         first_edge = edges[0]
#         v0, v1 = first_edge.vertices
#         coords: List[List[float]] = []
#         coords.append(vertex_coords.get(v0, [0, 0, 0]))
#         current = v1
#         for edge in edges[1:]:
#             a, b = edge.vertices
#             if a == current:
#                 nxt = b
#             elif b == current:
#                 nxt = a
#             else:
#                 # fallback if ordering is weird
#                 nxt = a
#             coords.append(vertex_coords.get(nxt, [0, 0, 0]))
#             current = nxt
#         return coords

#     def triangulate_fan(points: List[List[float]]) -> List[List[List[float]]]:
#         # very simple fan triangulation (assumes convex-ish, no holes)
#         if len(points) < 3:
#             return []
#         tris: List[List[List[float]]] = []
#         p0 = points[0]
#         for i in range(1, len(points) - 1):
#             tris.append([p0, points[i], points[i + 1]])
#         return tris

#     for item in items:
#         if item.type != "Face" or not item.wires:
#             continue
#         outer_wire_uuid = item.wires[0]  # ignore inner wires (holes) for now
#         ring = wire_vertices_order(outer_wire_uuid)
#         tris = triangulate_fan(ring)
#         processed_faces.append(
#             ProcessedFace(
#                 uuid=item.uuid,
#                 triangles=tris,
#                 dictionary=item.dictionary or {},
#             )
#         )

#     return UploadResponse(
#         vertices=processed_vertices,
#         faces=processed_faces,
#         parents=ParentsMap(parents=parents),
#         raw=[i.dict() for i in items],
#     )





@router.post("/upload-ifc")
async def upload_ifc(include_path: bool = False, tilt_min: float = 0.3, max_z_span: float = 1.0, min_floor_area: float = 9.0, file: UploadFile = File(...)):
    """
    Accept IFC upload and return a viewer contract.
    - include_path=True will also generate slab grid wires and a simple egress path.
    """
    filename = file.filename or "uploaded.ifc"
    if not filename.lower().endswith(".ifc"):
        raise HTTPException(status_code=400, detail="Only .ifc files are supported.")
    if heavy.locked():
        raise server_busy(ifc_process.INSTEAD)
    limit = settings.max_upload_mib * 1024 * 1024
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".ifc")
    try:
        # A piece at a time: the file is not held here while it is converted.
        with tmp:
            while piece := await file.read(1024 * 1024):
                tmp.write(piece)
                if tmp.tell() > limit:
                    raise HTTPException(
                        status_code=413, detail=f"IFC larger than {settings.max_upload_mib} MiB."
                    )
            if not tmp.tell():
                raise HTTPException(status_code=400, detail="Empty file provided.")
        # Off the event loop, and in a process of its own (ifc_process.py): a
        # file the native reader cannot survive ends only this request.
        answer = await run_in_threadpool(
            ifc_process.convert, tmp.name, include_path=include_path,
            tilt_min=tilt_min, max_z_span=max_z_span, min_floor_area=min_floor_area,
            max_triangles=settings.max_ifc_triangles,
        )
        return ifc_process.Answer(answer, media_type="application/json")
    finally:
        ifc_process.remove(tmp.name)
