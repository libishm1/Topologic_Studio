"""
The materials study's parametric family (fire-calibration-plan-2026-11-11.md,
16.9; tools/studies/materials-study.mjs runs it): buildings made as a
TopologicPy CellComplex of rooms, decomposed into walls, slabs, doors and
spaces, and written as IFC4 with IfcOpenShell, every wall and slab carrying
an IfcMaterialLayerSet named for its lining.

    python tools/studies/parametric_family.py room OUT.ifc [--width 5]
        [--depth 4] [--height 2.7] [--lining gypsum] [--furniture on|off]
    python tools/studies/parametric_family.py atrium OUT.ifc [--height 3.0]
        [--lining gypsum] [--furniture on|off]

Run it with the backend's venv (TopologicPy 0.9.86, IfcOpenShell 0.8.5),
e.g. TopologicStudio-Next/.venv-next/Scripts/python.exe.

The models, metres, IFC Z up:
  room    one room, `width` along x, `depth` along y, `height` clear, a
          0.9 x 2.1 m door in its south wall (y = 0) to the outside.
  atrium  two storeys of `height` clear over 0.2 m slabs: west and east wings
          (x 0 to 5 and 11 to 16) of two 5 x 5 m rooms a storey; between them
          a 6 m hall (x 5 to 11) on the ground floor and, above it, galleries
          (x 5 to 6.5 and 9.5 to 11) and a north landing (y 8 to 10) round a
          void (x 6.5 to 9.5, y 0 to 8) open through both storeys under the
          roof; every room a door to the hall or a gallery; a door from the
          hall to the outside; a straight stair in the void from the hall
          (y 2.96) to the landing (y 8).

Walls: exterior walls stand outside their cell's face (the room's clear size
is the cell's), interior walls are centred on the shared face, 0.25 and
0.15 m thick. Their layer sets: lining / core / lining (the lining 12.5 mm of
gypsum, 18 mm of softwood, 102.5 mm of brick; a concrete lining makes the
whole wall concrete), the core concrete. Slabs: the lining under concrete
(the first layer the ceiling side, IFC's AXIS3 from the bottom). Doors are
softwood, the furniture IfcFurniture (sofa, table, four chairs a room, named
as identify.js reads them, with PredefinedType). No railings round the void.
"""
import argparse
import sys

import numpy as np
import ifcopenshell
import ifcopenshell.api.aggregate
import ifcopenshell.api.context
import ifcopenshell.api.feature
import ifcopenshell.api.geometry
import ifcopenshell.api.material
import ifcopenshell.api.project
import ifcopenshell.api.root
import ifcopenshell.api.spatial
import ifcopenshell.api.unit
from topologicpy.Cell import Cell
from topologicpy.CellComplex import CellComplex
from topologicpy.Dictionary import Dictionary
from topologicpy.Topology import Topology
from topologicpy.Vertex import Vertex

SLAB = 0.2
EXTERIOR = 0.25
INTERIOR = 0.15
DOOR_W, DOOR_H, DOOR_T = 0.9, 2.1, 0.05
LININGS = {
    # name in the IFC (lib/linings.mjs reads these names), layer thickness (m)
    "gypsum": ("Gypsum board", 0.0125),
    "softwood": ("Softwood timber", 0.018),
    "brick": ("Brick", 0.1025),
    "mineralWool": ("Mineral wool", 0.05),
    "steel": ("Steel", 0.003),
    "glass": ("Glass", 0.01),
    "concrete": ("Concrete", None),
}
OPEN_KINDS = {"hall", "gallery", "landing", "void"}


# ---------------------------------------------------------------- topology


def prism(x0, y0, z0, x1, y1, z1, **meta):
    """A box cell carrying its name, kind and storey in its dictionary."""
    cell = Cell.Prism(origin=Vertex.ByCoordinates((x0 + x1) / 2, (y0 + y1) / 2, z0), width=x1 - x0, length=y1 - y0, height=z1 - z0, placement="bottom")
    keys = list(meta.keys())
    return Topology.SetDictionary(cell, Dictionary.ByKeysValues(keys, [meta[k] for k in keys]))


def meta_of(topology):
    d = Topology.Dictionary(topology)
    return {k: Dictionary.ValueAtKey(d, k) for k in Dictionary.Keys(d)}


def bbox(topology):
    xs, ys, zs = zip(*[Vertex.Coordinates(v) for v in Topology.Vertices(topology)])
    return min(xs), min(ys), min(zs), max(xs), max(ys), max(zs)


def room_cells(width, depth, height):
    return [prism(0, 0, 0, width, depth, height + SLAB, name="R1", long_name="Room", kind="room", storey=0)]


def atrium_cells(height):
    storey = height + SLAB
    cells = []
    for s in (0, 1):
        z0, z1 = s * storey, (s + 1) * storey
        level = "G" if s == 0 else "1"
        for wing, (x0, x1) in (("W", (0, 5)), ("E", (11, 16))):
            for part, (y0, y1) in (("S", (0, 5)), ("N", (5, 10))):
                cells.append(prism(x0, y0, z0, x1, y1, z1, name=f"{level}{wing}{part}", long_name=f"Room {level}{wing}{part}", kind="room", storey=s))
    cells.append(prism(5, 0, 0, 11, 10, storey, name="HALL", long_name="Atrium hall", kind="hall", storey=0))
    z0, z1 = storey, 2 * storey
    cells.append(prism(5, 0, z0, 6.5, 10, z1, name="GALW", long_name="Gallery west", kind="gallery", storey=1))
    cells.append(prism(9.5, 0, z0, 11, 10, z1, name="GALE", long_name="Gallery east", kind="gallery", storey=1))
    cells.append(prism(6.5, 8, z0, 9.5, 10, z1, name="LAND", long_name="Landing north", kind="landing", storey=1))
    cells.append(prism(6.5, 0, z0, 9.5, 8, z1, name="VOID", long_name="Atrium void - open to below", kind="void", storey=1))
    return cells


# ---------------------------------------------------------------- IFC


class Writer:
    def __init__(self, name):
        f = ifcopenshell.api.project.create_file(version="IFC4")
        self.f = f
        self.project = ifcopenshell.api.root.create_entity(f, ifc_class="IfcProject", name=name)
        units = [ifcopenshell.api.unit.add_si_unit(f, unit_type=t) for t in ("LENGTHUNIT", "AREAUNIT", "VOLUMEUNIT")]
        ifcopenshell.api.unit.assign_unit(f, units=units)
        model = ifcopenshell.api.context.add_context(f, context_type="Model")
        self.body = ifcopenshell.api.context.add_context(f, context_type="Model", context_identifier="Body", target_view="MODEL_VIEW", parent=model)
        self.site = ifcopenshell.api.root.create_entity(f, ifc_class="IfcSite", name="Site")
        self.building = ifcopenshell.api.root.create_entity(f, ifc_class="IfcBuilding", name="Building")
        ifcopenshell.api.aggregate.assign_object(f, products=[self.site], relating_object=self.project)
        ifcopenshell.api.aggregate.assign_object(f, products=[self.building], relating_object=self.site)
        self.storeys = {}
        self.materials = {}
        self.sets = {}
        self.counts = {}

    def storey(self, index, elevation):
        if index not in self.storeys:
            st = ifcopenshell.api.root.create_entity(self.f, ifc_class="IfcBuildingStorey", name="Ground floor" if index == 0 else f"Floor {index}")
            st.Elevation = elevation
            ifcopenshell.api.geometry.edit_object_placement(self.f, product=st, matrix=translation(0, 0, elevation))
            ifcopenshell.api.aggregate.assign_object(self.f, products=[st], relating_object=self.building)
            self.storeys[index] = st
        return self.storeys[index]

    def box(self, ifc_class, name, x0, y0, z0, x1, y1, z1, storey=None, predefined=None, long_name=None, contain=True):
        """An axis-aligned box element: an extruded rectangle placed at its low corner."""
        kw = {"predefined_type": predefined} if predefined else {}
        el = ifcopenshell.api.root.create_entity(self.f, ifc_class=ifc_class, name=name, **kw)
        if long_name is not None:
            el.LongName = long_name
        rep = ifcopenshell.api.geometry.add_wall_representation(self.f, context=self.body, length=x1 - x0, height=z1 - z0, thickness=y1 - y0)
        ifcopenshell.api.geometry.assign_representation(self.f, product=el, representation=rep)
        ifcopenshell.api.geometry.edit_object_placement(self.f, product=el, matrix=translation(x0, y0, z0))
        if storey is not None and contain:
            if ifc_class == "IfcSpace":
                ifcopenshell.api.aggregate.assign_object(self.f, products=[el], relating_object=storey)
            else:
                ifcopenshell.api.spatial.assign_container(self.f, products=[el], relating_structure=storey)
        self.counts[ifc_class] = self.counts.get(ifc_class, 0) + 1
        return el

    def material(self, name):
        if name not in self.materials:
            self.materials[name] = ifcopenshell.api.material.add_material(self.f, name=name)
        return self.materials[name]

    def layer_set(self, name, layers):
        """An IfcMaterialLayerSet of (material name, thickness m), first layer first."""
        if name not in self.sets:
            ls = ifcopenshell.api.material.add_material_set(self.f, name=name, set_type="IfcMaterialLayerSet")
            for mat, t in layers:
                layer = ifcopenshell.api.material.add_layer(self.f, layer_set=ls, material=self.material(mat))
                ifcopenshell.api.material.edit_layer(self.f, layer=layer, attributes={"LayerThickness": t})
            self.sets[name] = ls
        return self.sets[name]

    def assign(self, products, material):
        kind = "IfcMaterialLayerSet" if material.is_a("IfcMaterialLayerSet") else "IfcMaterial"
        ifcopenshell.api.material.assign_material(self.f, products=products, type=kind, material=material)

    def door(self, wall, name, along, x, y, z, thickness, storey):
        """A door leaf of DOOR_W x DOOR_H at plan point (x, y) on a wall along `along`, with its opening through the wall."""
        hw, ht = DOOR_W / 2, thickness / 2 + 0.05
        if along == "x":
            o = (x - hw, y - ht, z, x + hw, y + ht, z + DOOR_H)
            leaf = (x - hw, y - DOOR_T / 2, z, x + hw, y + DOOR_T / 2, z + DOOR_H)
        else:
            o = (x - ht, y - hw, z, x + ht, y + hw, z + DOOR_H)
            leaf = (x - DOOR_T / 2, y - hw, z, x + DOOR_T / 2, y + hw, z + DOOR_H)
        opening = self.box("IfcOpeningElement", f"Opening {name}", *o, storey=None, contain=False)
        ifcopenshell.api.feature.add_feature(self.f, feature=opening, element=wall)
        door = self.box("IfcDoor", name, *leaf, storey=storey, predefined="DOOR")
        door.OverallWidth, door.OverallHeight = DOOR_W, DOOR_H
        ifcopenshell.api.feature.add_filling(self.f, opening=opening, element=door)
        self.assign([door], self.material("Softwood timber"))
        return door

    def write(self, path):
        self.f.write(path)


def translation(x, y, z):
    m = np.eye(4)
    m[0:3, 3] = (x, y, z)
    return m


# ---------------------------------------------------------------- the family


def wall_layers(lining, thickness):
    name, t = LININGS[lining]
    if t is None or 2 * t >= thickness:
        return f"Wall {int(round(thickness * 1000))} - concrete", [("Concrete", thickness)]
    return f"Wall {int(round(thickness * 1000))} - {name.lower()} lined", [(name, t), ("Concrete", round(thickness - 2 * t, 4)), (name, t)]


def slab_layers(lining):
    name, t = LININGS[lining]
    if t is None or t >= SLAB / 2:
        return "Slab 200 - concrete", [("Concrete", SLAB)]
    return f"Slab 200 - {name.lower()} lined", [(name, t), ("Concrete", round(SLAB - t, 4))]


def furnish(w, room, storey_el, z0, door_side):
    """A sofa against the wall opposite the door, a table off the room's centre, four chairs round it."""
    x0, y0, x1, y1 = room
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    items = []
    if door_side in ("S", "N"):
        sy = y1 - 0.95 if door_side == "S" else y0 + 0.05
        items.append(("Sofa", "SOFA", (cx - 1.0, sy, z0, cx + 1.0, sy + 0.9, z0 + 0.85)))
        tx, ty = cx + 1.2 if (x1 - x0) > 4 else cx, cy - 0.6 if door_side == "N" else cy - 0.2
    else:
        sx = x0 + 0.05 if door_side == "E" else x1 - 0.95
        items.append(("Sofa", "SOFA", (sx, cy - 1.0, z0, sx + 0.9, cy + 1.0, z0 + 0.85)))
        tx, ty = (cx + 0.6 if door_side == "E" else cx - 0.6), cy + 1.2
    items.append(("Dining table", "TABLE", (tx - 0.6, ty - 0.4, z0, tx + 0.6, ty + 0.4, z0 + 0.75)))
    for n, (dx, dy) in enumerate(((-0.85, 0), (0.85, 0), (0, -0.65), (0, 0.65))):
        ccx, ccy = tx + dx, ty + dy
        items.append((f"Chair {n + 1}", "CHAIR", (ccx - 0.225, ccy - 0.225, z0, ccx + 0.225, ccy + 0.225, z0 + 0.9)))
    for name, pre, b in items:
        el = w.box("IfcFurniture", name, *b, storey=storey_el, predefined=pre)
        w.assign([el], w.material("Softwood timber" if pre != "SOFA" else "Upholstery"))


def build(kind, args):
    cells = room_cells(args.width, args.depth, args.height) if kind == "room" else atrium_cells(args.height)
    cc = CellComplex.ByCells(cells, transferDictionaries=True)
    parts = CellComplex.Decompose(cc)
    storey_h = args.height + SLAB
    w = Writer(f"Materials study: {kind}")
    storeys = {s: w.storey(s, s * storey_h) for s in sorted({meta_of(c)["storey"] for c in Topology.Cells(cc)})}
    wall_name, wall_set = wall_layers(args.lining, EXTERIOR)
    iwall_name, iwall_set = wall_layers(args.lining, INTERIOR)
    ext_set = w.layer_set(wall_name, wall_set)
    int_set = w.layer_set(iwall_name, iwall_set)
    slab_set = w.layer_set(*slab_layers(args.lining))

    def cells_of(face):
        return [meta_of(c) | {"bbox": bbox(c)} for c in Topology.SuperTopologies(face, cc, "cell")]

    # Spaces: each cell's clear volume.
    rooms = []
    for c in Topology.Cells(cc):
        m = meta_of(c)
        x0, y0, z0, x1, y1, z1 = bbox(c)
        w.box("IfcSpace", m["name"], x0, y0, z0, x1, y1, z1 - SLAB, storey=storeys[m["storey"]], predefined="SPACE", long_name=m["long_name"])
        rooms.append((m, (x0, y0, z0, x1, y1, z1)))

    # Walls, from the vertical faces; doors in them.
    doors = []
    wall_count = 0
    for external, faces in ((True, parts["externalVerticalFaces"]), (False, parts["internalVerticalFaces"])):
        for face in faces:
            x0, y0, z0, x1, y1, z1 = bbox(face)
            adj = cells_of(face)
            if not external and all(a["kind"] in OPEN_KINDS for a in adj):
                continue  # the open atrium: no wall between hall, galleries, landing and void
            along = "x" if abs(y1 - y0) < 1e-6 else "y"
            t = EXTERIOR if external else INTERIOR
            storey = min(a["storey"] for a in adj)
            if external:
                cb = adj[0]["bbox"]
                if along == "x":
                    inside = (cb[1] + cb[4]) / 2 > y0
                    wy0, wy1 = (y0 - t, y0) if inside else (y0, y0 + t)
                    box = (x0 - t, wy0, z0 - (SLAB if z0 < 1e-6 else 0), x1 + t, wy1, z1)
                else:
                    inside = (cb[0] + cb[3]) / 2 > x0
                    wx0, wx1 = (x0 - t, x0) if inside else (x0, x0 + t)
                    box = (wx0, y0 - t, z0 - (SLAB if z0 < 1e-6 else 0), wx1, y1 + t, z1)
            else:
                box = (x0, y0 - t / 2, z0, x1, y0 + t / 2, z1 - SLAB) if along == "x" else (x0 - t / 2, y0, z0, x0 + t / 2, y1, z1 - SLAB)
            wall_count += 1
            wall = w.box("IfcWall", f"{'Exterior' if external else 'Interior'} wall {wall_count}", *box, storey=storeys[storey], predefined="SOLIDWALL")
            w.assign([wall], ext_set if external else int_set)
            kinds = sorted(a["kind"] for a in adj)
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            mid = ((box[0] + box[3]) / 2, (box[1] + box[4]) / 2)
            door_here = False
            if kind == "room" and external and along == "x" and y0 < 1e-6:
                door_here = True  # the room's south wall
            if kind == "atrium" and not external and "room" in kinds and any(k in ("hall", "gallery") for k in kinds):
                door_here = True  # a room's door to the hall or a gallery
            if kind == "atrium" and external and adj[0]["kind"] == "hall" and along == "x" and y0 < 1e-6:
                door_here = True  # the hall's door to the outside
            if door_here:
                px, py = (cx, mid[1]) if along == "x" else (mid[0], cy)
                doors.append(w.door(wall, f"Door {len(doors) + 1}", along, px, py, z0, t, storeys[storey]))

    # Slabs: under the ground cells, between storeys (none under the void), and the roof.
    def slab(face, z_lo, name, storey):
        x0, y0, _, x1, y1, _ = bbox(face)
        el = w.box("IfcSlab", name, x0, y0, z_lo, x1, y1, z_lo + SLAB, storey=storeys[storey], predefined="ROOF" if name.startswith("Roof") else "FLOOR")
        w.assign([el], slab_set)

    for face in parts["bottomHorizontalFaces"]:
        slab(face, bbox(face)[2] - SLAB, "Ground slab", 0)
    for face in parts["internalHorizontalFaces"]:
        adj = cells_of(face)
        if any(a["kind"] == "void" for a in adj):
            continue
        slab(face, bbox(face)[2] - SLAB, "Floor slab", min(a["storey"] for a in adj))
    for face in parts["topHorizontalFaces"]:
        slab(face, bbox(face)[2] - SLAB, "Roof slab", max(storeys))

    # The stair in the void: 18 risers from the hall to the landing at y 8.
    if kind == "atrium":
        stair = ifcopenshell.api.root.create_entity(w.f, ifc_class="IfcStair", name="Stair", predefined_type="STRAIGHT_RUN_STAIR")
        ifcopenshell.api.spatial.assign_container(w.f, products=[stair], relating_structure=storeys[0])
        risers, going = 18, 0.28
        rise = storey_h / risers
        y_top = 8.0
        flights = []
        for n in range(risers):
            ys = y_top - (risers - n) * going
            flights.append(w.box("IfcStairFlight", f"Step {n + 1}", 7.4, ys, n * rise, 8.6, ys + going, (n + 1) * rise, storey=storeys[0], predefined="STRAIGHT", contain=False))
        ifcopenshell.api.aggregate.assign_object(w.f, products=flights, relating_object=stair)
        w.assign(flights, w.material("Concrete"))

    if args.furniture == "on":
        for m, (x0, y0, z0, x1, y1, z1) in rooms:
            if m["kind"] != "room":
                continue
            side = "S" if kind == "room" else ("E" if x1 <= 5 + 1e-6 else "W")
            furnish(w, (x0, y0, x1, y1), storeys[m["storey"]], z0, side)

    w.write(args.out)
    return w.counts, len(doors)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("kind", choices=["room", "atrium"])
    p.add_argument("out")
    p.add_argument("--width", type=float, default=5.0)
    p.add_argument("--depth", type=float, default=4.0)
    p.add_argument("--height", type=float, default=None, help="clear height (m): 2.7 for room, 3.0 for atrium")
    p.add_argument("--lining", choices=sorted(LININGS), default="gypsum")
    p.add_argument("--furniture", choices=["on", "off"], default="on")
    args = p.parse_args(argv)
    if args.height is None:
        args.height = 2.7 if args.kind == "room" else 3.0
    counts, doors = build(args.kind, args)
    print(f"{args.out}: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())) + f"; {doors} doors")
    return 0


if __name__ == "__main__":
    sys.exit(main())
