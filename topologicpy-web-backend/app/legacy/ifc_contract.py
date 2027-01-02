"""An IFC file as the viewer contract of ``/upload-ifc``, read with ifcopenshell.

Apart from ``contract.py`` so that it can run in a process of its own
(``ifc_process.py``) without loading TopologicPy or FastAPI there.
"""
from __future__ import annotations

import json
import math
import os
import sys
from typing import Optional

from ..config import settings
from .stair_path import floor_paths, grow_box, touching


#: Exit code of a process that wrote why there is no contract. Not a small
#: number: a native library that gives up can end its process with one of those.
TOLD = 43


class IfcProblem(Exception):
    """Why a file has no contract: the HTTP status and the words for the answer.
    FastAPI's own error would load it here for nothing (16 MB)."""

    def __init__(self, status_code: int, detail: str):
        super().__init__(detail)
        self.status_code, self.detail = status_code, detail


def convert_ifc_to_contract(file_path: str, include_path: bool = False, tilt_min: float = 0.3, max_z_span: float = 1.0, min_floor_area: float = 9.0, max_triangles: Optional[int] = None):
    """
    Parse IFC with ifcopenshell.geom and return viewer contract.
    If include_path is True, generate:
      - grid wires on each floor/slab element
      - a simple multi-floor egress polyline (red, thick)
    """
    max_triangles = max_triangles or settings.max_ifc_triangles
    try:
        import ifcopenshell
        import ifcopenshell.geom
    except Exception as exc:
        raise IfcProblem(status_code=500, detail=f"IFC library unavailable: {exc}")

    try:
        model = ifcopenshell.open(file_path)
    except Exception as exc:
        raise IfcProblem(status_code=422, detail=f"Failed to read IFC: {exc}")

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
        nonlocal vertex_uid_seq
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
        except MemoryError:
            raise  # Leaving the element out would show a model with a part missing.
        except Exception:
            continue
        geom = shape.geometry
        verts = getattr(geom, "verts", None) or getattr(geom, "vertices", None) or ()
        inds = getattr(geom, "faces", None) or getattr(geom, "indices", None) or ()
        name_upper = str(getattr(product, "Name", "") or "").upper()
        otype_upper = str(getattr(product, "ObjectType", "") or "").upper()
        try:
            ptype_upper = product.is_a().upper()
        except Exception:
            ptype_upper = ""
        hint_floor = any(w in name_upper for w in ["FLOOR", "SLAB"]) or any(w in otype_upper for w in ["FLOOR", "SLAB"]) or ("FLOOR" in ptype_upper or "SLAB" in ptype_upper)
        hint_stair = any(w in name_upper for w in ["STAIR", "STAIRS"]) or any(w in otype_upper for w in ["STAIR", "STAIRS"]) or ("STAIR" in ptype_upper)

        triangle_count += len(inds) // 3
        if triangle_count > max_triangles:
            raise IfcProblem(
                status_code=413,
                detail=f"This model has more than {max_triangles:,} triangles, too many for "
                "this server's memory. Open it with Open IFC instead: that runs in the browser.",
            )

        # Each corner's coordinates once, shared by the triangles that meet
        # there, and each vertex looked up once per product, in the order the
        # triangles first use it.
        corners = [list(verts[i : i + 3]) for i in range(0, len(verts), 3)]
        for idx in dict.fromkeys(inds):
            add_vertex(*corners[idx])
        in_order = [corners[idx] for idx in inds]
        triangles = [in_order[i : i + 3] for i in range(0, len(in_order), 3)]

        # What follows is only for the floors and stairs of include_path.
        pxs, pys, pzs = [], [], []
        normals = []
        if include_path:
            pxs = [c[0] for c in in_order]
            pys = [c[1] for c in in_order]
            pzs = [c[2] for c in in_order]
            for tri_coords in triangles:
                (x1, y1, z1), (x2, y2, z2), (x3, y3, z3) = tri_coords
                ux, uy, uz = x2 - x1, y2 - y1, z2 - z1
                vx, vy, vz = x3 - x1, y3 - y1, z3 - z1
                cx, cy, cz = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
                norm = math.sqrt(cx * cx + cy * cy + cz * cz)
                if norm > 1e-6:
                    nx, ny, nz = cx / norm, cy / norm, cz / norm
                    normals.append((nx, ny, nz))
                    if abs(nz) >= HORIZONTAL_DOT:
                        area = 0.5 * norm
                        if TREAD_AREA_MIN <= area <= TREAD_AREA_MAX:
                            xs = [p[0] for p in tri_coords]
                            ys = [p[1] for p in tri_coords]
                            zs_ = [p[2] for p in tri_coords]
                            w_x = max(xs) - min(xs)
                            w_y = max(ys) - min(ys)
                            if max(w_x, w_y) <= MAX_TREAD_WIDTH:
                                tread_candidates.append({
                                    "minx": min(xs),
                                    "maxx": max(xs),
                                    "miny": min(ys),
                                    "maxy": max(ys),
                                    "z": sum(zs_) / 3.0,
                                    "area": area,
                                })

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

    if not faces:
        raise IfcProblem(status_code=422, detail="IFC parsed but no renderable geometry found.")

    return {
        "vertices": vertices,
        "edges": edges,
        "faces": faces,
        "raw": raw,
        **({"path": path_report} if path_report else {}),
    }


#: Items of a list turned into text at a time.
_BLOCK = 2000


def _write(answer: dict, out) -> None:
    """The answer as compact JSON, a block of each list at a time: whole, its
    text would be in memory beside it, and ``json.dump`` takes three times as long."""
    encode = json.JSONEncoder(separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode
    for i, (name, value) in enumerate(answer.items()):
        out.write(("," if i else "{") + encode(name) + ":")
        if not isinstance(value, list):
            out.write(encode(value))
            continue
        out.write("[")
        for at in range(0, len(value), _BLOCK):
            out.write(("," if at else "") + encode(value[at : at + _BLOCK])[1:-1])
        out.write("]")
    out.write("}")


def main(source: str, target: str, options: str) -> int:
    """Write the contract to ``target`` and return 0, or why there is none and return TOLD."""
    # Loaded by ifcopenshell.geom where it is installed, for a setting not used
    # here: without it this process starts in half the time and two thirds of
    # the memory.
    sys.modules["OCC"] = None
    try:
        # Linux only. The server's other answers, /health among them, go first,
        # and should the memory run out this process is ended, not the server.
        os.nice(10)
        with open("/proc/self/oom_score_adj", "w") as score:
            score.write("1000")
    except (AttributeError, OSError):
        pass
    try:
        answer, code = convert_ifc_to_contract(source, **json.loads(options)), 0
    except IfcProblem as exc:
        answer, code = {"status": exc.status_code, "detail": exc.detail}, TOLD
    with open(target, "w", encoding="utf-8") as out:
        _write(answer, out)
    return code


if __name__ == "__main__":
    raise SystemExit(main(*sys.argv[1:4]))
