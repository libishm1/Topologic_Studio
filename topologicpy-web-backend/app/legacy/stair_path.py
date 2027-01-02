"""The path drawn over a server-processed IFC's floors: which stair joins two of them.

Used by ``ifc_contract.convert_ifc_to_contract``. Floors and stairs are plain boxes
(``minx`` to ``maxy``, ``z``, ``z_min``, ``z_max``), so the rules are tested
without a geometry kernel.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

Point = Tuple[float, float, float]

#: How far a stair's foot or head may be from a floor's height (m): a floor's
#: is the middle of its slab, and a flight can end a riser short of it.
REACH = 1.0
#: Two stair parts this near in plan (m) are one stair: a flight and its landing.
TOUCH = 0.5


def touching(a: Dict, b: Dict, gap: float = TOUCH) -> bool:
    """Whether two boxes meet in plan, within ``gap``."""
    return (
        a["minx"] <= b["maxx"] + gap
        and b["minx"] <= a["maxx"] + gap
        and a["miny"] <= b["maxy"] + gap
        and b["miny"] <= a["maxy"] + gap
    )


def grow_box(boxes: Dict, key, xs: Sequence[float], ys: Sequence[float], zs: Sequence[float]) -> None:
    """Widen ``boxes[key]`` to hold these points: a stair's parts under the stair."""
    new = {"minx": min(xs), "maxx": max(xs), "miny": min(ys), "maxy": max(ys), "z_min": min(zs), "z_max": max(zs)}
    old = boxes.get(key)
    if old:
        new = {k: (max if k in ("maxx", "maxy", "z_max") else min)(v, old[k]) for k, v in new.items()}
    boxes[key] = new


def _centre(box: Dict) -> Tuple[float, float]:
    return 0.5 * (box["minx"] + box["maxx"]), 0.5 * (box["miny"] + box["maxy"])


def stair_between(stairs: Sequence[Dict], lower: Dict, upper: Dict) -> Optional[Dict]:
    """The stair from one floor up to the next, or ``None`` when no stair serves both.

    Parts that meet in plan between the two floors count as one stair, so two
    flights and a landing do. Of several, the one with the shortest way past it.
    """
    z0, z1 = lower["z"], upper["z"]
    parts = [s for s in stairs if min(s["z_max"], z1) - max(s["z_min"], z0) > 0.3]
    groups: List[List[Dict]] = []
    for part in parts:
        met = [g for g in groups if any(touching(part, other) for other in g)]
        groups = [g for g in groups if g not in met] + [[part, *(p for g in met for p in g)]]
    best, best_way = None, None
    (ax, ay), (bx, by) = _centre(lower), _centre(upper)
    for group in groups:
        z_min, z_max = min(s["z_min"] for s in group), max(s["z_max"] for s in group)
        if z_min > z0 + REACH or z_max < z1 - REACH:
            continue
        box = {
            "minx": min(s["minx"] for s in group),
            "maxx": max(s["maxx"] for s in group),
            "miny": min(s["miny"] for s in group),
            "maxy": max(s["maxy"] for s in group),
        }
        cx, cy = _centre(box)
        way = ((cx - ax) ** 2 + (cy - ay) ** 2) ** 0.5 + ((cx - bx) ** 2 + (cy - by) ** 2) ** 0.5
        if best is None or way < best_way:
            best_way = way
            best = {"cx": cx, "cy": cy, "z_min": max(z_min, z0), "z_max": min(z_max, z1)}
    return best


def floor_paths(floors: Sequence[Dict], stairs: Sequence[Dict]) -> Tuple[List[List[Point]], int]:
    """Lines from floor to floor by the stairs, and how many neighbouring floors none joins.

    A line ends where no stair goes on: joining the floors anyway drew the path
    straight through the slab.
    """
    ordered = sorted(floors, key=lambda b: b["z"])
    lines: List[List[Point]] = []
    line: List[Point] = []
    unjoined = 0
    for i, floor in enumerate(ordered):
        cx, cy = _centre(floor)
        line.append((cx, cy, floor["z"] + 0.1))
        if i + 1 == len(ordered):
            break
        stair = stair_between(stairs, floor, ordered[i + 1])
        if stair is None:
            unjoined += 1
            lines.append(line)
            line = []
            continue
        line.append((stair["cx"], stair["cy"], stair["z_min"] + 0.05))
        line.append((stair["cx"], stair["cy"], stair["z_max"] - 0.05))
    lines.append(line)
    return [points for points in lines if len(points) >= 2], unjoined
