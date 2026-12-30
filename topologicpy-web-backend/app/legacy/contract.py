"""Legacy TopologicPy JSON-contract endpoints, moved verbatim from Classic.

This is the ``/upload-topology`` and ``/upload-ifc`` workflow that predates the
IFC egress pipeline. It is carried across unchanged on purpose: it is not on
the performance-critical path, it is the part of the app most entangled with
TopologicPy's own JSON contract, and rewriting it at the same time as the
viewer would have made regressions impossible to attribute.

The edits versus Classic: the hard-coded ``sys.path.append`` to a developer's
machine is gone, the FastAPI routes are on an ``APIRouter``, and ``/upload-ifc``
writes one face per product and takes the stairs from ``stair_path``.
"""
from __future__ import annotations

import json
import math
import os
import tempfile
from collections import defaultdict
from typing import Any, Dict, List, Optional, Union

from fastapi import APIRouter, Body, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse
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
from .helpers import (
    _build_adjacency,
    _build_cell_grid,
    _estimate_step_size,
    _vertex_coord_map,
    register_legacy_graph,
)
from .stair_path import floor_paths, grow_box, touching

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
    limit = settings.max_upload_mib * 1024 * 1024
    data = await file.read(limit + 1)
    if not data:
        raise HTTPException(status_code=400, detail="Empty file provided.")
    if len(data) > limit:
        raise HTTPException(
            status_code=413, detail=f"IFC larger than {settings.max_upload_mib} MiB."
        )
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".ifc")
    try:
        tmp.write(data)
        tmp.flush()
        tmp.close()
        # Parsing is synchronous and slow: keep it off the event loop. The
        # answer is written as it is: returned as a dictionary, FastAPI copied
        # the whole of it first, on a server with 512 MB.
        return await run_in_threadpool(
            lambda: JSONResponse(convert_ifc_to_contract(
                tmp.name, include_path=include_path,
                tilt_min=tilt_min, max_z_span=max_z_span, min_floor_area=min_floor_area,
            ))
        )
    finally:
        try:
            os.unlink(tmp.name)
        except OSError:
            pass


def convert_ifc_to_contract(file_path: str, include_path: bool = False, tilt_min: float = 0.3, max_z_span: float = 1.0, min_floor_area: float = 9.0):
    """
    Parse IFC with ifcopenshell.geom and return viewer contract.
    If include_path is True, generate:
      - grid wires on each floor/slab element
      - a simple multi-floor egress polyline (red, thick)
    """
    try:
        import ifcopenshell
        import ifcopenshell.geom
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"IFC library unavailable: {exc}")

    try:
        model = ifcopenshell.open(file_path)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Failed to read IFC: {exc}")

    geom_settings = ifcopenshell.geom.settings()
    geom_settings.set(geom_settings.USE_WORLD_COORDS, True)

    vertices = []
    vertex_index = {}
    faces = []
    raw = []
    edges = []
    vertex_uid_seq = 0
    face_uid_seq = 0
    edge_uid_seq = 0
    triangle_count = 0
    path_report = None

    floor_bboxes = []
    floor_bboxes_hint = []
    stair_bboxes_hint = []
    cell_nodes = []
    cell_adjacency = {}
    cell_bboxes = []
    all_bbox = {
        "minx": math.inf,
        "maxx": -math.inf,
        "miny": math.inf,
        "maxy": -math.inf,
        "minz": math.inf,
        "maxz": -math.inf,
    }
    # Geometry-first stair detection buffers and thresholds
    tread_candidates = []
    HORIZONTAL_DOT = 0.95
    TREAD_AREA_MIN = 0.25
    TREAD_AREA_MAX = 3.00
    RISER_MIN = 0.12
    RISER_MAX = 0.22
    MIN_STEPS = 4
    MAX_TREAD_WIDTH = 1.8
    DELTA_Z_TOL = 0.04
    XY_OVERLAP_MIN = 0.25

    def add_vertex(x, y, z):
        nonlocal vertex_uid_seq, all_bbox
        key = (round(x, 6), round(y, 6), round(z, 6))
        if key in vertex_index:
            return vertex_index[key]
        uid = f"v{vertex_uid_seq}"
        vertex_uid_seq += 1
        vertex_index[key] = uid
        vertices.append({
            "type": "Vertex",
            "uid": uid,
            "coordinates": [x, y, z],
            "dictionary": {"uid": uid},
        })
        all_bbox["minx"] = min(all_bbox["minx"], x)
        all_bbox["maxx"] = max(all_bbox["maxx"], x)
        all_bbox["miny"] = min(all_bbox["miny"], y)
        all_bbox["maxy"] = max(all_bbox["maxy"], y)
        all_bbox["minz"] = min(all_bbox["minz"], z)
        all_bbox["maxz"] = max(all_bbox["maxz"], z)
        return uid

    def add_edge(v0, v1, color="red", width=2, kind=None):
        nonlocal edge_uid_seq
        uid = f"e{edge_uid_seq}"
        edge_uid_seq += 1
        edge_dict = {"edgeColor": color, "edgeWidth": width}
        if kind:
            edge_dict["edgeKind"] = kind
        edges.append({
            "type": "Edge",
            "uid": uid,
            "vertices": [v0, v1],
            "dictionary": edge_dict,
        })
        return uid

    def is_floor(product) -> bool:
        try:
            ptype = product.is_a()
        except Exception:
            ptype = ""
        name = getattr(product, "Name", "") or ""
        upper = str(name).upper()
        return (
            "SLAB" in upper
            or "FLOOR" in upper
            or "SLAB" in ptype.upper()
            or "FLOOR" in ptype.upper()
        )

    def _overlap_xy(a, b):
        dx = min(a["maxx"], b["maxx"]) - max(a["minx"], b["minx"])
        dy = min(a["maxy"], b["maxy"]) - max(a["miny"], b["miny"])
        return dx, dy

    



    def detect_stairs_from_treads(cands):
        if not cands:
            return []
        filtered = []
        for c in cands:
            width = max(c["maxx"] - c["minx"], c["maxy"] - c["miny"])
            if width <= MAX_TREAD_WIDTH and TREAD_AREA_MIN <= c.get("area", 0) <= TREAD_AREA_MAX:
                filtered.append(c)
        if len(filtered) < MIN_STEPS:
            return []
        filtered.sort(key=lambda x: x["z"])
        chains = []
        visited = set()
        for i, base in enumerate(filtered):
            if i in visited:
                continue
            chain = [i]
            visited.add(i)
            current = i
            while True:
                best = None
                best_dz = 1e9
                cz = filtered[current]["z"]
                for j in range(current + 1, len(filtered)):
                    if j in visited:
                        continue
                    dz = filtered[j]["z"] - cz
                    if dz < RISER_MIN:
                        continue
                    if dz > RISER_MAX:
                        break
                    dx, dy = _overlap_xy(filtered[current], filtered[j])
                    if dx < XY_OVERLAP_MIN or dy < XY_OVERLAP_MIN:
                        continue
                    if dz < best_dz:
                        best = j
                        best_dz = dz
                if best is None:
                    break
                chain.append(best)
                visited.add(best)
                current = best
            if len(chain) >= MIN_STEPS:
                chains.append(chain)
        # drop very shallow stacks (likely noise)
        filtered_chains = []
        for ch in chains:
            zs_tmp = [filtered[idx]["z"] for idx in ch]
            if (max(zs_tmp) - min(zs_tmp)) >= 0.6:
                filtered_chains.append(ch)
        chains = filtered_chains

        results = []
        for chain in chains:
            zs = [filtered[idx]["z"] for idx in chain]
            dzs = [zs[k+1] - zs[k] for k in range(len(zs)-1)]
            if dzs and (max(dzs) - min(dzs)) > DELTA_Z_TOL:
                continue
            minx = min(filtered[idx]["minx"] for idx in chain)
            maxx = max(filtered[idx]["maxx"] for idx in chain)
            miny = min(filtered[idx]["miny"] for idx in chain)
            maxy = max(filtered[idx]["maxy"] for idx in chain)
            z_min = min(filtered[idx].get("z", 0.0) for idx in chain)
            z_max = max(filtered[idx].get("z", 0.0) for idx in chain)
            pts = [
                (minx, miny), (minx, maxy), (maxx, miny), (maxx, maxy)
            ]
            results.append({
                "minx": minx,
                "maxx": maxx,
                "miny": miny,
                "maxy": maxy,
                "z": sum(zs) / len(zs),
                "z_min": z_min,
                "z_max": z_max,
                "pts": pts,
                "is_stair": True,
            })
        return results

    # A stair is often written without a shape of its own, its parts as slabs or
    # generic building element parts: they are gathered under it.
    stair_of = {}
    part_boxes = {}
    if include_path:
        for stair in model.by_type("IfcStair"):
            for rel in getattr(stair, "IsDecomposedBy", None) or ():
                for part in rel.RelatedObjects or ():
                    stair_of[part.id()] = stair.id()

    for product in model.by_type("IfcProduct"):
        if not getattr(product, "Representation", None):
            continue
        try:
            shape = ifcopenshell.geom.create_shape(geom_settings, product)
        except Exception:
            continue
        geom = shape.geometry
        verts = getattr(geom, "verts", None) or getattr(geom, "vertices", None)
        inds = getattr(geom, "faces", None) or getattr(geom, "indices", None)
        name_upper = str(getattr(product, "Name", "") or "").upper()
        otype_upper = str(getattr(product, "ObjectType", "") or "").upper()
        try:
            ptype_upper = product.is_a().upper()
        except Exception:
            ptype_upper = ""
        hint_floor = any(w in name_upper for w in ["FLOOR", "SLAB"]) or any(w in otype_upper for w in ["FLOOR", "SLAB"]) or ("FLOOR" in ptype_upper or "SLAB" in ptype_upper)
        hint_stair = any(w in name_upper for w in ["STAIR", "STAIRS"]) or any(w in otype_upper for w in ["STAIR", "STAIRS"]) or ("STAIR" in ptype_upper)

        pxs, pys, pzs = [], [], []
        normals = []
        triangles = []
        triangle_count += len(inds) // 3
        if triangle_count > settings.max_ifc_triangles:
            raise HTTPException(
                status_code=413,
                detail=f"This model has more than {settings.max_ifc_triangles:,} triangles, too many for "
                "this server's memory. Open it with Open IFC instead: that runs in the browser.",
            )

        for i in range(0, len(inds), 3):
            tri_idxs = inds[i : i + 3]
            tri_coords = []
            for idx in tri_idxs:
                base = idx * 3
                x, y, z = verts[base : base + 3]
                add_vertex(x, y, z)
                tri_coords.append([x, y, z])
                pxs.append(x)
                pys.append(y)
                pzs.append(z)
            if len(tri_coords) == 3:
                (x1, y1, z1), (x2, y2, z2), (x3, y3, z3) = tri_coords
                ux, uy, uz = x2 - x1, y2 - y1, z2 - z1
                vx, vy, vz = x3 - x1, y3 - y1, z3 - z1
                cx, cy, cz = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
                norm = math.sqrt(cx * cx + cy * cy + cz * cz)
                if norm > 1e-6:
                    nx, ny, nz = cx / norm, cy / norm, cz / norm
                    normals.append((nx, ny, nz))
                    if include_path and abs(nz) >= HORIZONTAL_DOT and len(tri_coords) == 3:
                        area = 0.5 * norm
                        if TREAD_AREA_MIN <= area <= TREAD_AREA_MAX:
                            xs = [p[0] for p in tri_coords]
                            ys = [p[1] for p in tri_coords]
                            zs_ = [p[2] for p in tri_coords]
                            w_x = max(xs) - min(xs)
                            w_y = max(ys) - min(ys)
                            if max(w_x, w_y) <= MAX_TREAD_WIDTH:
                                cxc = sum(xs) / 3.0
                                cyc = sum(ys) / 3.0
                                czc = sum(zs_) / 3.0
                                tread_candidates.append({
                                    "minx": min(xs),
                                    "maxx": max(xs),
                                    "miny": min(ys),
                                    "maxy": max(ys),
                                    "z": czc,
                                    "area": area,
                                })
            triangles.append(tri_coords)

        # One face per product, holding all its triangles, with one record of
        # what it is. A face and a record per triangle took about 2 kB each,
        # and the page drew each as a mesh of its own.
        about = {
            "ifc_guid": getattr(product, "GlobalId", None),
            "ifc_name": getattr(product, "Name", None),
            "ifc_type": product.is_a() if hasattr(product, "is_a") else None,
        }
        if triangles:
            faces.append({"type": "Face", "uid": f"f{face_uid_seq}", "triangles": triangles, "dictionary": about})
            face_uid_seq += 1
        raw.append(about)

        parent = stair_of.get(product.id())
        if parent is not None and "STAIR" not in ptype_upper and pxs:
            grow_box(part_boxes, parent, pxs, pys, pzs)
        elif include_path and (is_floor(product) or hint_stair) and pxs and pys and pzs:
            span_x = max(pxs) - min(pxs)
            span_y = max(pys) - min(pys)
            area = span_x * span_y
            z_span = max(pzs) - min(pzs)
            avg_abs_nz = sum(abs(n[2]) for n in normals) / len(normals) if normals else 1.0
            heuristic_stair = (1.0 <= z_span <= 4.0) and max(span_x, span_y) >= 1.0 and 0.2 <= avg_abs_nz <= 0.8 and (z_span / max(span_x, span_y) >= 0.2)
            is_stair_flag = bool(hint_stair or heuristic_stair)
            # The least floor area is for floors: a flight covers 3 to 5 m2, and
            # held to it every normal stair was dropped.
            if "STAIR" in ptype_upper or (area >= min_floor_area and (avg_abs_nz >= tilt_min or z_span <= max_z_span)):
                pts2d = list({(round(x, 4), round(y, 4)) for x, y in zip(pxs, pys)})
                record = {
                    "minx": min(pxs),
                    "maxx": max(pxs),
                    "miny": min(pys),
                    "maxy": max(pys),
                    "z": sum(pzs) / len(pzs),
                    "z_min": min(pzs),
                    "z_max": max(pzs),
                    "pts": pts2d,
                    "is_stair": is_stair_flag,
                }
                floor_bboxes.append(record)
                if hint_floor:
                    floor_bboxes_hint.append(dict(record))
                if is_stair_flag:
                    stair_bboxes_hint.append(dict(record))

    for box in part_boxes.values():
        stair_bboxes_hint.append({
            **box,
            "z": 0.5 * (box["z_min"] + box["z_max"]),
            "pts": [(x, y) for x in (box["minx"], box["maxx"]) for y in (box["miny"], box["maxy"])],
            "is_stair": True,
        })

    # build coarse cell graph (simple mode)
    cell_nodes, cell_adjacency, cell_step = _build_cell_grid(all_bbox)

    if include_path:
        # geometry-first stair detection from tread candidates (no IFC annotations needed)
        detected_stairs = detect_stairs_from_treads(tread_candidates)
        if detected_stairs:
            floor_bboxes.extend(detected_stairs)

    if include_path:
        # Prefer named floors if provided; otherwise use geometric detection
        if floor_bboxes_hint:
            floor_bboxes = floor_bboxes_hint
        if stair_bboxes_hint:
            floor_bboxes = floor_bboxes + stair_bboxes_hint

    if include_path and floor_bboxes:
        # merge nearby floors (mezzanines) to reduce duplicate grids
        floor_bboxes.sort(key=lambda b: b["z"])
        merged = []
        MIN_GAP = 1.5  # meters: floors closer than this merge together

        for bbox in floor_bboxes:
            record = dict(bbox)
            record["count"] = 1
            if not merged:
                merged.append(record)
                continue
            last = merged[-1]
            alike = bool(record.get("is_stair")) == bool(last.get("is_stair"))
            # Two stairs at one height are two stairs unless they meet in plan.
            if abs(record["z"] - last["z"]) <= MIN_GAP and alike and (not record.get("is_stair") or touching(record, last)):
                last["minx"] = min(last["minx"], record["minx"])
                last["maxx"] = max(last["maxx"], record["maxx"])
                last["miny"] = min(last["miny"], record["miny"])
                last["maxy"] = max(last["maxy"], record["maxy"])
                last["z_min"] = min(last.get("z_min", last["z"]), record.get("z_min", record["z"]))
                last["z_max"] = max(last.get("z_max", last["z"]), record.get("z_max", record["z"]))
                pts = last.get("pts", []) + record.get("pts", [])
                last["pts"] = pts
                last["is_stair"] = last.get("is_stair") or record.get("is_stair")
                last["count"] += 1
                last["z"] = (last["z"] * (last["count"] - 1) + record["z"]) / last["count"]
            else:
                merged.append(record)
        floor_bboxes = []
        for m in merged:
            m.pop("count", None)
            floor_bboxes.append(m)

        # precompute medial axis (approx.) per floor using PCA of footprint points

        for bbox in floor_bboxes:
            pts = bbox.get("pts") or []
            if len(pts) >= 2:
                cx = sum(p[0] for p in pts) / len(pts)
                cy = sum(p[1] for p in pts) / len(pts)
                sx = sy = sxy = 0.0
                for x, y in pts:
                    dx = x - cx
                    dy = y - cy
                    sx += dx * dx
                    sy += dy * dy
                    sxy += dx * dy
                n = len(pts)
                sx /= n; sy /= n; sxy /= n
                trace = sx + sy
                det = sx * sy - sxy * sxy
                tmp = (trace * trace) / 4 - det
                lam = trace / 2 + (tmp ** 0.5 if tmp > 0 else 0)
                if abs(sxy) < 1e-6 and abs(lam - sx) < 1e-9:
                    dir_vec = (1.0, 0.0)
                else:
                    dir_vec = (sxy, lam - sx)
                norm = (dir_vec[0] ** 2 + dir_vec[1] ** 2) ** 0.5
                if norm < 1e-9:
                    dir_vec = (1.0, 0.0)
                    norm = 1.0
                dir_vec = (dir_vec[0] / norm, dir_vec[1] / norm)

                # project points on axis to find span
                min_t = 1e18
                max_t = -1e18
                for x, y in pts:
                    t = (x - cx) * dir_vec[0] + (y - cy) * dir_vec[1]
                    if t < min_t:
                        min_t = t
                    if t > max_t:
                        max_t = t
                start_xy = (cx + dir_vec[0] * min_t, cy + dir_vec[1] * min_t)
                end_xy = (cx + dir_vec[0] * max_t, cy + dir_vec[1] * max_t)
                z = bbox["z"] + 0.1
                bbox["medial_start"] = (start_xy[0], start_xy[1], z)
                bbox["medial_end"] = (end_xy[0], end_xy[1], z)

        # Split floors and stairs for path generation
        floors_only = [b for b in floor_bboxes if not b.get("is_stair")]
        stairs_only = [b for b in floor_bboxes if b.get("is_stair")]
        if not floors_only:
            floors_only = list(floor_bboxes)

        # Add stair connectors
        for st in stairs_only:
            if st.get("z_min") is None or st.get("z_max") is None:
                continue
            cx = 0.5 * (st["minx"] + st["maxx"])
            cy = 0.5 * (st["miny"] + st["maxy"])
            lower_uid = add_vertex(cx, cy, st["z_min"] + 0.05)
            upper_uid = add_vertex(cx, cy, st["z_max"] - 0.05)
            add_edge(lower_uid, upper_uid, color="red", width=4, kind="stair")


        for bbox in floor_bboxes:
            span_x = bbox["maxx"] - bbox["minx"]
            span_y = bbox["maxy"] - bbox["miny"]
            step = max(min(span_x, span_y) / (6.0 if bbox.get("is_stair") else 12.0), 0.5 if bbox.get("is_stair") else 0.75)
            z = bbox["z"] + 0.05
            x_values = []
            y_values = []
            n_x = max(2, int(span_x / step) + 1)
            n_y = max(2, int(span_y / step) + 1)
            for i in range(n_x + 1):
                x_values.append(bbox["minx"] + i * step)
            for j in range(n_y + 1):
                y_values.append(bbox["miny"] + j * step)

            grid_color = "#88bbff" if bbox.get("is_stair") else "#8888ff"
            for x in x_values:
                v0 = add_vertex(x, bbox["miny"], z)
                v1 = add_vertex(x, bbox["maxy"], z)
                add_edge(v0, v1, color=grid_color, width=1, kind="grid")
            for y in y_values:
                v0 = add_vertex(bbox["minx"], y, z)
                v1 = add_vertex(bbox["maxx"], y, z)
                add_edge(v0, v1, color=grid_color, width=1, kind="grid")
            # For stairs, add a simple diagonal guide along the run
            if bbox.get("is_stair") and bbox.get("z_max") is not None:
                diag_start = add_vertex(bbox["minx"], bbox["miny"], bbox.get("z_min", bbox["z"]))
                diag_end = add_vertex(bbox["maxx"], bbox["maxy"], bbox.get("z_max", bbox["z"]))
                add_edge(diag_start, diag_end, color="red", width=2, kind="stair_diag")

        # The path from floor to floor, by the stairs that serve both. Where none
        # does it stops, rather than going through the slab.
        lines, unjoined = floor_paths(floors_only, [s for s in stairs_only if s.get("z_min") is not None and s.get("z_max") is not None])
        path_report = {"floors": len(floors_only), "unjoined": unjoined}
        if not lines:
            # No stair joins any two floors: each floor's own long axis.
            lines = [[b["medial_start"], b["medial_end"]] for b in floors_only if b.get("medial_start") and b.get("medial_end")]
        for points in lines:
            prev_uid = add_vertex(*points[0])
            for pt in points[1:]:
                cur_uid = add_vertex(*pt)
                add_edge(prev_uid, cur_uid, color="red", width=6, kind="path")
                prev_uid = cur_uid

    # Classic assigned a module-global LAST_GRAPHS here, so two tabs clobbered
    # each other. Both graphs now go into the shared store under their mode.
    vertex_coords = _vertex_coord_map(vertices)
    wire_adjacency = _build_adjacency(edges, vertex_coords.keys(), {"grid", "stair", "stair_diag"})
    cell_coords = {n["id"]: n["center"] for n in cell_nodes}
    register_legacy_graph("wire", vertex_coords, wire_adjacency)
    register_legacy_graph("cell", cell_coords, cell_adjacency, bboxes=cell_nodes)

    if not faces:
        raise HTTPException(status_code=422, detail="IFC parsed but no renderable geometry found.")

    return {
        "vertices": vertices,
        "edges": edges,
        "faces": faces,
        "raw": raw,
        **({"path": path_report} if path_report else {}),
    }
