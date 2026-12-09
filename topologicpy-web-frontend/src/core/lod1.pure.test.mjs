/**
 * Pure-function unit tests targeting uncovered geometry paths in lod1.js:
 * concave/holed roomPoint, triangulate with holes, lod1FromIfcSpaces
 * (multi-storey spaces, doors, stacked cores, IfcStair flights),
 * lod1ToEgressGeometry (roof terrace slabMinus, straightFlight, rampSolid,
 * lifts, door frames), and parseGeoJSONPlan edge cases.
 */
import test from "node:test";
import assert from "node:assert/strict";
import {
  lod1FromIfcSpaces,
  lod1ToEgressGeometry,
  parseGeoJSONPlan,
  pointInRoom,
  ringArea,
  roomPoint,
  triangulate,
} from "./lod1.js";

/** Closed box in viewer Y-up frame. */
function boxY(x0, y0, z0, x1, y1, z1, itemId) {
  const positions = Float32Array.from([
    x0, y0, z0, x1, y0, z0, x1, y0, z1, x0, y0, z1,
    x0, y1, z0, x1, y1, z0, x1, y1, z1, x0, y1, z1,
  ]);
  const indices = Uint32Array.from([
    0, 2, 1, 0, 3, 2,
    4, 5, 6, 4, 6, 7,
    0, 1, 5, 0, 5, 4,
    1, 2, 6, 1, 6, 5,
    2, 3, 7, 2, 7, 6,
    3, 0, 4, 3, 4, 7,
  ]);
  return { itemId, positions, indices };
}

test("lod1.roomPoint returns an interior point for concave U-shapes and rooms with central holes", () => {
  // U-shaped footprint whose polygon centroid falls in the empty central notch.
  const uShape = {
    footprint: [[0, 0], [10, 0], [10, 10], [8, 10], [8, 2], [2, 2], [2, 10], [0, 10]],
    holes: [],
  };
  const ptU = roomPoint(uShape);
  assert.equal(pointInRoom(ptU[0], ptU[1], uShape), true, `U-shape probe ${ptU} must lie inside room`);

  // Square courtyard ring with central hole covering the centroid (5, 5).
  const ringRoom = {
    footprint: [[0, 0], [10, 0], [10, 10], [0, 10]],
    holes: [[[2, 2], [2, 8], [8, 8], [8, 2]]],
  };
  const ptRing = roomPoint(ringRoom);
  assert.equal(pointInRoom(ptRing[0], ptRing[1], ringRoom), true, `holed probe ${ptRing} must lie inside ring`);
});

test("lod1.triangulate bridges interior holes and preserves exact net area", () => {
  const outer = [[0, 0], [10, 0], [10, 10], [0, 10]];
  const hole = [[3, 3], [3, 7], [7, 7], [7, 3]]; // 4 x 4 = 16 m^2 hole
  const { points, indices } = triangulate(outer, [hole]);
  assert.equal(indices.length % 3, 0);
  assert.ok(indices.length >= 24);
  let area = 0;
  for (let i = 0; i < indices.length; i += 3) {
    const a = points[indices[i]];
    const b = points[indices[i + 1]];
    const c = points[indices[i + 2]];
    area += Math.abs((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])) / 2;
  }
  assert.ok(Math.abs(area - (ringArea(outer) - Math.abs(ringArea(hole)))) < 1e-6);
});

test("lod1FromIfcSpaces extracts multi-storey rooms, doors, stacked cores, IfcStair flights, and warnings", () => {
  // Two storeys (y=0 and y=3, height 3 m):
  // Level 0: Lobby (x=0..6, z=-4..0), Office (x=6..12, z=-4..0), Lift Shaft (x=0..2, z=-6..-4)
  // Level 1: Upper Hall (x=0..12, z=-4..0), Lift Shaft (x=0..2, z=-6..-4)
  const spaces = [
    boxY(0, 0, -4, 6, 3, 0, 1),
    boxY(6, 0, -4, 12, 3, 0, 2),
    boxY(0, 0, -6, 2, 3, -4, 3),
    boxY(0, 3, -4, 12, 6, 0, 4),
    boxY(0, 3, -6, 2, 6, -4, 5),
  ];
  // Doors: between Lobby & Office (x=6, z=-2), exit on Lobby south face (x=3, z=0),
  // inside-room door (x=3, z=-2), and unplaced remote door (x=50, z=-2).
  const doors = [
    boxY(5.95, 0, -2.5, 6.05, 2.1, -1.5, 101),
    boxY(2.5, 0, -0.05, 3.5, 2.1, 0.05, 102),
    boxY(2.95, 0, -2.5, 3.05, 2.1, -1.5, 103),
    boxY(50, 0, -2.5, 50.1, 2.1, -1.5, 104),
  ];
  // Two overlapping IfcStair flight meshes forming one straight stair from Lobby (x=4..5, y=0) to Upper Hall (x=8..9, y=3).
  const stairs = [
    boxY(4, 0, -3, 6.5, 1.6, -1.8, 201),
    boxY(6.3, 1.5, -3, 9, 3, -1.8, 202),
  ];
  const semantics = {
    storeys: [
      { name: "Ground", elevation: 0 },
      { name: "First", elevation: 3 },
    ],
    spaces: [
      { id: 1, name: "Lobby" },
      { id: 2, name: "Office" },
      { id: 3, name: "Lift 1" },
      { id: 4, name: "Upper Hall" },
      { id: 5, name: "Lift 2" },
    ],
    doors: [
      { id: 101, widthM: 1.0, exit: false },
      { id: 102, widthM: 1.1, exit: true },
    ],
  };

  const model = lod1FromIfcSpaces({ spaces, doors, stairs, semantics, upAxis: "y" });
  assert.equal(model.levels.length, 2);
  assert.equal(model.levels[0].name, "Ground");
  assert.equal(model.levels[1].name, "First");
  assert.equal(model.rooms.length, 5);
  assert.equal(model.doors.length, 2);
  assert.equal(model.doors.filter((d) => d.kind === "exit").length, 1);
  // Expect both the stacked lift link and the IfcStair link.
  assert.ok(model.links.some((l) => l.kind === "lift"));
  assert.ok(model.links.some((l) => l.kind === "stair" && Array.isArray(l.line)));
  assert.ok(model.meta.warnings.some((w) => w.includes("both sides")));
  assert.ok(model.meta.warnings.some((w) => w.includes("no space beside them")));
});

test("lod1ToEgressGeometry builds straight stairs, ramps, roof terraces minus shafts (slabMinus), and door frames", () => {
  const model = {
    levels: [
      { id: "L0", name: "Ground", ffl: 0, height: 3 },
      { id: "L1", name: "Roof Terrace", ffl: 3, height: 3 },
    ],
    rooms: [
      { id: "r0", name: "Ground Hall", class: "Corridor", level: "L0", ffl: 0, height: 3, area: 120, footprint: [[0, 0], [12, 0], [12, 10], [0, 10]], holes: [], walkable: true },
      // Separate stair room beside r0 so r0 itself is not a stair lowerEnd and produces a walkable roof terrace.
      { id: "s0", name: "Stair Base", class: "Stair", level: "L0", ffl: 0, height: 3, area: 24, footprint: [[-4, 2], [0, 2], [0, 8], [-4, 8]], holes: [], walkable: true },
      { id: "s1", name: "Stair Top", class: "Stair", level: "L1", ffl: 3, height: 3, area: 24, footprint: [[-4, 2], [0, 2], [0, 8], [-4, 8]], holes: [], walkable: true },
      // Upper room covering only left third of r0 -> right two-thirds of r0 roof becomes walkable terrace.
      { id: "r1", name: "Penthouse", class: "Unit", level: "L1", ffl: 3, height: 3, area: 40, footprint: [[0, 0], [4, 0], [4, 10], [0, 10]], holes: [], walkable: true },
      // Non-walkable mechanical tank standing on the terrace -> triggers slabMinus.
      { id: "tank", name: "Water Tank", class: "Shaft", level: "L1", ffl: 3, height: 2, area: 4, footprint: [[8, 4], [10, 4], [10, 6], [8, 6]], holes: [], walkable: false },
      // Separate ramp lower/upper rooms on L0 and L1.
      { id: "r2", name: "Ramp Lobby", class: "Corridor", level: "L0", ffl: 0, height: 3, area: 12, footprint: [[12, 0], [16, 0], [16, 3], [12, 3]], holes: [], walkable: true },
      { id: "r3", name: "Ramp Top", class: "Corridor", level: "L1", ffl: 3, height: 3, area: 12, footprint: [[12, 0], [16, 0], [16, 3], [12, 3]], holes: [], walkable: true },
    ],
    doors: [
      // Terrace door from Penthouse to outside (not an exit) -> activates terrace slab on L1.
      { id: "d-terrace", position: [4, 5, 3], direction: [0, 1], level: "L1", kind: "door", rooms: ["r1", null], width: 1.0 },
      // Ground floor exit door.
      { id: "d-exit", position: [2, 0, 0], direction: [1, 0], level: "L0", kind: "exit", rooms: ["r0", null], width: 1.2 },
    ],
    links: [
      // Straight stair with explicit walking line (hits straightFlight).
      {
        id: "stair-1",
        kind: "stair",
        rooms: ["s0", "s1"],
        position: [-2, 5],
        width: 1.2,
        footprint: [[-3.5, 2], [-0.5, 2], [-0.5, 8], [-3.5, 8]],
        line: [[-2, 2.5], [-2, 7.5]],
      },
      // Ramp link (hits rampSolid).
      {
        id: "ramp-1",
        kind: "ramp",
        rooms: ["r2", "r3"],
        position: [14, 1.5],
        width: 1.5,
        footprint: [[12.5, 0.5], [15.5, 0.5], [15.5, 2.5], [12.5, 2.5]],
      },
    ],
    meta: { boundary: "shared" },
  };

  const geom = lod1ToEgressGeometry(model, { upAxis: "y" });
  assert.ok(geom.floors.length >= 4, "expected base slabs plus sliced terrace slabs from slabMinus");
  assert.ok(geom.roofMeshes.length >= 1, "expected roof slabs retained for fire grid");
  assert.ok(geom.stairs.length >= 2, "expected straight stair flight and ramp meshes");
  assert.ok(geom.doors.length === 2);
  assert.ok(geom.walls.length > 0);
});

test("parseGeoJSONPlan reads polygons with holes, MultiPolygons, doors, and stair/ramp links", () => {
  const fc = {
    type: "FeatureCollection",
    name: "Test Plan",
    features: [
      {
        type: "Feature",
        properties: { kind: "room", id: "R1", name: "Hall", level: "L0", ffl: 0, height: 3 },
        geometry: {
          type: "Polygon",
          coordinates: [
            [[0, 0], [10, 0], [10, 8], [0, 8], [0, 0]],
            [[4, 3], [6, 3], [6, 5], [4, 5], [4, 3]],
          ],
        },
      },
      {
        type: "Feature",
        properties: { kind: "room", id: "R2", name: "Upper", level: "L1", ffl: 3, height: 3 },
        geometry: {
          type: "MultiPolygon",
          coordinates: [[[[0, 0], [10, 0], [10, 8], [0, 8], [0, 0]]]],
        },
      },
      {
        type: "Feature",
        properties: { kind: "exit", id: "D1", level: "L0", width: 1.1 },
        geometry: { type: "Point", coordinates: [5, 0] },
      },
      {
        type: "Feature",
        properties: { kind: "stair", id: "S1", level: "L0", levels: ["L0", "L1"], rooms: ["R1", "R2"], width: 1.2 },
        geometry: { type: "LineString", coordinates: [[2, 2], [2, 6]] },
      },
    ],
  };

  const model = parseGeoJSONPlan(fc);
  assert.equal(model.rooms.length, 2);
  assert.equal(model.rooms[0].holes.length, 1);
  assert.equal(model.levels.length, 2);
  assert.equal(model.doors.length, 1);
  assert.equal(model.links.length, 1);
});
