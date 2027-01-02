/**
 * Picks in cut-off rooms, ramps, storeys with a lower part, and terraces paved
 * over a roof slab: four places where a room or its floor was lost, or put on
 * the wrong side of a wall, without a word.
 */
import test from "node:test";
import assert from "node:assert/strict";
import { gridLevel, rooms, runFine } from "./egressRun.js";
import { buildLatticeGraph, floorLevels } from "./lattice.js";
import { findRoute, snap } from "./route.js";
import { rampOf } from "./stairs.js";

let id = 1;
const mesh = (v, ix) => ({ itemId: id++, positions: Float32Array.from(v.flat()), indices: Uint32Array.from(ix) });
const quad = (a, b, c, d) => mesh([a, b, c, d], [0, 2, 1, 0, 3, 2]);
/** A box in the viewer frame, y up. */
const box = (x0, z0, x1, z1, y0, y1) =>
  mesh(
    [[x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1], [x0, y1, z0], [x1, y1, z0], [x1, y1, z1], [x0, y1, z1]],
    [0, 1, 2, 0, 2, 3, 4, 6, 5, 4, 7, 6, 0, 4, 5, 0, 5, 1, 1, 5, 6, 1, 6, 2, 2, 6, 7, 2, 7, 3, 3, 7, 4, 3, 4, 0],
  );
const world = (parts) => ({ floors: [], stairs: [], walls: [], doors: [], spaces: [], obstacles: [], ceilings: [], roofMeshes: [], ...parts });
const graphOf = (geo, more = {}) => {
  const b = buildLatticeGraph({ ...geo, upAxis: "y", spacing: 0.5, agentHeight: 0.75, ...more });
  return { ...b, nodes: b.points, doors: b.doorReport, upAxis: "y", spacing: 0.5, agentHeight: 0.75 };
};
const audit = (geo, names, levels, more = {}) => {
  const g = graphOf(geo, more);
  const n = g.nodes.length / 3, exit = g.doors[0].node;
  const doorWidth = new Float32Array(n);
  doorWidth[exit] = 1;
  return runFine(g, { exits: [exit], levels, useWalls: true, limit: 60, occupantArea: 9, doorWidth, profile: "icc", cell: 0.05 }, geo, rooms(geo, names, "y"), names);
};

/** Two flat grids of places, 0.5 m apart, `gap` between them: a big hall and a small room nothing joins to it. */
function hallAndRoom(across, small, gap = 1) {
  const nodes = [], edges = [];
  for (const [ox, w, h] of [[0, across, across], [across * 0.5 - 0.5 + gap, small, small]]) {
    const base = nodes.length / 3;
    for (let j = 0; j < h; j += 1) {
      for (let i = 0; i < w; i += 1) {
        nodes.push(ox + i * 0.5, 0, j * 0.5);
        if (i) edges.push(base + j * w + i - 1, base + j * w + i);
        if (j) edges.push(base + (j - 1) * w + i, base + j * w + i);
      }
    }
  }
  return { nodes: Float32Array.from(nodes), edges: Uint32Array.from(edges) };
}

test("a pick in a cut-off room of a large model stays in that room, and has no route", () => {
  // 70 x 70 places: 1 % of the graph is 49, more than the room's 36.
  const g = hallAndRoom(70, 6);
  const pick = [35.5, 0, 1];
  assert.ok(snap(g, pick) >= 4900, "the start is in the room picked, not through its wall");
  const route = findRoute(g, pick, [1, 0, 1]);
  assert.equal(route.found, false);
  assert.match(route.note, /separate parts/);
});

test("a scrap of a few places is still not taken for a room", () => {
  const g = hallAndRoom(20, 2);
  assert.ok(snap(g, [10.2, 0, 0.6]) < 400);
});

test("a terrace paved over its roof slab keeps its floor", () => {
  const places = (paving) => {
    id = 1;
    const g = graphOf(world({
      floors: [box(0, 0, 14, 10, -0.2, 0), box(0, 0, 8, 10, 2.8, 3), box(8, 0, 14, 10, 3 - paving, 3)],
      roofMeshes: [box(8, 0, 14, 10, 2.7, 3 - paving), box(0, 0, 8, 10, 5.8, 6)],
      walls: [box(-0.2, 0, 0, 10, 0, 6), box(14, 0, 14.2, 10, 0, 4), box(8, 0, 8.2, 4, 3, 6), box(8, 6, 8.2, 10, 3, 6)],
    }));
    let n = 0;
    for (let i = 0; i < g.nodes.length / 3; i += 1) if (Math.abs(g.nodes[i * 3 + 1] - 3.75) < 0.1 && g.nodes[i * 3] > 8.5) n += 1;
    return n;
  };
  // About 5.5 x 10 m at 0.5 m spacing.
  for (const paving of [0.05, 0.2]) assert.ok(places(paving) > 180, `${paving} m of paving keeps ${places(paving)} places`);
});

test("a low roof over the floor still takes the floor's headroom", () => {
  id = 1;
  const g = graphOf(world({
    floors: [box(0, 0, 8, 8, -0.2, 0), box(0, 0, 8, 8, 2.8, 3)],
    roofMeshes: [box(-0.5, -0.5, 8.5, 8.5, 4.2, 4.4)],
    walls: [box(-0.2, 0, 0, 8, 0, 6)],
  }));
  for (let i = 0; i < g.nodes.length / 3; i += 1) assert.ok(g.nodes[i * 3 + 1] < 3, "no place under 1.2 m of headroom");
});

/** A hall, and a room `rise` m higher at the end of a 4.2 m ramp, drawn as a slab or as an IfcRamp. */
function rampWorld(as, rise) {
  id = 1;
  const T = 0.1;
  const ramp = quad([6, 0, 2], [10.2, rise, 2], [10.2, rise, 3.5], [6, 0, 3.5]);
  const flat = (x0, z0, x1, z1, y) => quad([x0, y, z0], [x1, y, z0], [x1, y, z1], [x0, y, z1]);
  const floors = [flat(0, 0, 6, 6, 0), flat(10.2, 0, 16, 6, rise)];
  const spaces = [box(0.02, 0.02, 5.98, 5.98, 0, 2.8), box(10.22, 0.02, 15.98, 5.98, rise, 2.8)];
  const geo = world({
    floors: as === "slab" ? [...floors, ramp] : floors,
    stairs: as === "ramp" ? [ramp] : [],
    walls: [box(-T, -T, 16 + T, 0, 0, 3), box(-T, 6, 16 + T, 6 + T, 0, 3), box(-T, 0, 0, 2.5, 0, 3), box(-T, 3.5, 0, 6, 0, 3), box(16, 0, 16 + T, 6, 0, 3), box(6, 0, 10.2, 2, 0, 3), box(6, 3.5, 10.2, 6, 0, 3)],
    doors: [box(-T, 2.5, 0, 3.5, 0, 2.1)],
    spaces,
  });
  return { geo, names: new Map([[spaces[0].itemId, "Hall"], [spaces[1].itemId, "Raised room"]]) };
}

test("a room at the top of a 1 in 14 IfcRamp is counted, as when the ramp is drawn as a slab", () => {
  const found = ["slab", "ramp"].map((as) => {
    const { geo, names } = rampWorld(as, 0.3);
    const s = audit(geo, names, [0.15]).storeys[0];
    return { onFoot: s.audit.rooms.onFoot, byChair: s.audit.rooms.byChair, lost: +s.noWayOut.toFixed(1), far: +s.farthest.toFixed(1) };
  });
  assert.deepEqual(found[1], found[0]);
  assert.equal(found[1].onFoot, 2);
  assert.equal(found[1].byChair, 2);
});

test("a ramp steeper than 1 in 12 is walked, and stops a wheelchair", () => {
  for (const as of ["slab", "ramp"]) {
    const { geo, names } = rampWorld(as, 0.6);
    const s = audit(geo, names, [0.3]).storeys[0];
    assert.equal(s.audit.rooms.onFoot, 2, as);
    assert.equal(s.audit.rooms.byChair, 1, as);
    const issue = s.audit.issues.find((i) => i.name === "Raised room");
    assert.equal(issue.kind, "Ramp too steep");
    assert.equal(issue.measured, "1 in 7.0");
    assert.equal(issue.required, "1 in 12 at most");
  }
});

test("a staircase is not a ramp", () => {
  id = 1;
  const treads = [0, 1, 2, 3, 4].map((k) => box(k * 0.3, 0, (k + 1) * 0.3, 1.2, 0, 0.17 * (k + 1)));
  const flight = mesh([], []);
  const v = [], ix = [];
  for (const t of treads) {
    for (const i of t.indices) ix.push(i + v.length / 3);
    v.push(...t.positions);
  }
  // A handrail's sloping top, 5 cm wide.
  const o = v.length / 3;
  v.push(0, 0.9, 1.15, 1.5, 1.1, 1.15, 1.5, 1.1, 1.2, 0, 0.9, 1.2);
  ix.push(o, o + 2, o + 1, o, o + 3, o + 2);
  flight.positions = Float32Array.from(v);
  flight.indices = Uint32Array.from(ix);
  assert.equal(rampOf(flight, { up: 1, h0: 0, h1: 2 }), null);
});

/** A 10 x 10 m hall at 0 with a lower hall `wide` m wide at -1.2 beside it, down five steps, and a storey above. */
function lowerHall(wide) {
  id = 1;
  const stairs = [1, 2, 3, 4, 5].map((k) => box(10 + (k - 1) * 0.3, 4, 10 + k * 0.3, 6, -1.2, -k * 0.2));
  for (const s of stairs) s.itemId = 900;
  const E = 10 + wide;
  const spaces = [box(0.05, 0.05, 9.95, 9.95, 0, 2.7), box(10.05, 0.05, E - 0.05, 9.95, -1.2, 2.7)];
  const geo = world({
    floors: [box(0, 0, 10, 10, -0.2, 0), box(10, 0, E, 10, -1.4, -1.2), box(0, 0, 10, 10, 2.8, 3)],
    stairs,
    walls: [box(-0.2, -0.2, E + 0.2, 0, -1.4, 6), box(-0.2, 10, E + 0.2, 10.2, -1.4, 6), box(-0.2, 0, 0, 4.5, 0, 6), box(-0.2, 5.5, 0, 10, 0, 6), box(E, 0, E + 0.2, 10, -1.4, 6)],
    doors: [box(-0.2, 4.5, 0, 5.5, 0, 2.1)],
    spaces,
  });
  return { geo, names: new Map([[spaces[0].itemId, "Hall"], [spaces[1].itemId, "Lower hall"]]) };
}

test("a storey with a lower part is measured at its main floor, and names the room it leaves out", () => {
  const storeys = [{ name: "Ground", elevation: 0 }, { name: "First", elevation: 3 }];
  for (const wide of [3, 7]) {
    const { geo, names } = lowerHall(wide);
    const levels = floorLevels(geo.floors, "y", { stairs: geo.stairs, storeys });
    assert.equal(levels.length, 2, "one storey, with a lower part");
    const s = audit(geo, names, levels, { storeys }).storeys[0];
    assert.equal(s.audit.rooms.onFoot, 1, `${wide} m wide`);
    assert.equal(s.audit.rooms.byChair, 1);
    assert.deepEqual(s.audit.notMeasured.map((r) => [r.name, +r.above.toFixed(2)]), [["Lower hall", -1.2]]);
  }
});

test("the measuring grid keeps the storey's level where that takes in all its floor", () => {
  assert.equal(gridLevel([0, 0, 0, 0.3, 0.3], 0.15), 0.15);
  assert.equal(gridLevel([], 1.5), 1.5);
  // Mean height of a floor at 0 and one at -1.2: neither is on the grid.
  assert.equal(gridLevel([...Array(60).fill(0), ...Array(40).fill(-1.2)], -0.48), 0);
  // Not a height on the way up a ramp.
  assert.equal(gridLevel([...Array(50).fill(0), ...Array.from({ length: 9 }, (_, i) => 0.1 * (i + 1))], 0.5), 0);
});

test("half storeys the file declares stay storeys; undeclared steps still join their floor", () => {
  id = 1;
  const heights = [0, 1.45, 2.9, 4.35];
  const floors = heights.map((h, k) => box(k % 2 ? 8 : 0, 0, k % 2 ? 16 : 8, 8, h - 0.2, h));
  const round = (a) => a.map((x) => +x.toFixed(2));
  assert.deepEqual(round(floorLevels(floors, "y", { storeys: heights.map((elevation, k) => ({ name: `Level ${k}`, elevation })) })), heights);
  assert.equal(floorLevels(floors, "y").length, 1, "without declared storeys, as before");
  // Declared 0.45 m apart: a step within one storey, not two storeys.
  const near = [box(0, 0, 8, 8, -0.2, 0), box(8, 0, 16, 8, 0.25, 0.45)];
  assert.equal(floorLevels(near, "y", { storeys: [{ name: "A", elevation: 0 }, { name: "B", elevation: 0.45 }] }).length, 1);
});
