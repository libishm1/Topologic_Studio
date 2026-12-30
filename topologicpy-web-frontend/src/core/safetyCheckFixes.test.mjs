/**
 * Regression and edge-case tests for the 10 safety-check false-pass fixes
 * (P4-02, P4-03, P710-01, P710-02, P4-01, P3-01, P3-02, P3-03, P3-04, P4-04).
 */
import test from "node:test";
import assert from "node:assert/strict";
import { codeCheck, judgeStoreyExits } from "./codeCheck.js";
import * as accessAudit from "./accessAudit.js";
const { auditStorey, snapStairToBody } = accessAudit;
import { storeyRaster } from "./floorRaster.js";
import { commonPaths, criticalDoors, egressMap, exitField, prepareEgress } from "./egressMap.js";
import { clearWidth } from "./ifcSemantics.js";
import { simulateCrowd } from "./crowd.js";
import { KIND_DOOR, KIND_FLOOR, KIND_STAIR, buildLatticeGraph } from "./lattice.js";
import { pickAutoPoints, summarizeResults } from "./workflowMode.js";

/** Build a W x D floor grid at spacing 1 m, y = level + 0.75. */
function makeWing(nodes, kinds, edges, { x0, z0, w, d, level = 0 }) {
  const base = nodes.length / 3;
  const id = (x, z) => base + z * w + x;
  for (let z = 0; z < d; z += 1) {
    for (let x = 0; x < w; x += 1) {
      nodes.push(x0 + x, level + 0.75, z0 + z);
      kinds.push(KIND_FLOOR);
      if (x > 0) edges.push(id(x - 1, z), id(x, z));
      if (z > 0) edges.push(id(x, z - 1), id(x, z));
    }
  }
  return { base, id };
}

function box3(x0, y0, z0, x1, y1, z1) {
  const positions = Float32Array.from([
    x0, y0, z0, x1, y0, z0, x1, y0, z1, x0, y0, z1,
    x0, y1, z0, x1, y1, z0, x1, y1, z1, x0, y1, z1,
  ]);
  const indices = Uint32Array.from([
    0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7,
    0, 1, 5, 0, 5, 4, 1, 2, 6, 1, 6, 5,
    2, 3, 7, 2, 7, 6, 3, 0, 4, 3, 4, 7,
  ]);
  return { positions, indices };
}

const roomRect = (name, x0, z0, x1, z1, floor = 0) => ({
  name,
  floor,
  area: (x1 - x0) * (z1 - z0),
  footprint: Float64Array.from([x0, z0, x1, z0, x1, z1, x0, z0, x1, z1, x0, z1]),
  rect: {
    centre: [(x0 + x1) / 2, (z0 + z1) / 2],
    axis: x1 - x0 >= z1 - z0 ? [1, 0] : [0, 1],
    half: [Math.max(x1 - x0, z1 - z0) / 2, Math.min(x1 - x0, z1 - z0) / 2],
  },
});

// ---------------------------------------------------------------------------
// 1. P4-02 (codeCheck.js): Exits pooled across a wall splitting a storey
// ---------------------------------------------------------------------------
test("P4-02: wall splitting a storey judges exits and separation per connected part", () => {
  // Two disconnected wings on Ground, each 20 x 25 m (500 m2 -> 56 occupants > 49),
  // so each wing requires 2 exits. Each wing only has 1 exit.
  const nodes = [], kinds = [], edges = [];
  const left = makeWing(nodes, kinds, edges, { x0: 0, z0: 0, w: 20, d: 25, level: 0 });
  const right = makeWing(nodes, kinds, edges, { x0: 25, z0: 0, w: 20, d: 25, level: 0 });
  const graph = {
    nodes: Float32Array.from(nodes),
    edges: Uint32Array.from(edges),
    kinds: Uint8Array.from(kinds),
    upAxis: "y",
    agentHeight: 0.75,
    spacing: 1,
  };
  const r = codeCheck(graph, { exits: [left.id(0, 0), right.id(19, 24)], levels: [0] });
  const st = r.storeys[0];
  assert.equal(st.checks.find((c) => c.id === "exits").status, "fail", "each 56-occ wing only has 1 exit");
  assert.equal(st.checks.find((c) => c.id === "separation").status, "n/a", "no single wing has 2 exits to separate");
});

test("P4-02: exit separation fails when a wing requiring 2 exits has them too close despite a 3rd exit across a wall", () => {
  const nodes = [], kinds = [], edges = [];
  // 15 x 15 m wing has maxTravel = 25 m > 22.86 m single-exit limit -> 2 exits required.
  const left = makeWing(nodes, kinds, edges, { x0: 0, z0: 0, w: 15, d: 15, level: 0 });
  const right = makeWing(nodes, kinds, edges, { x0: 30, z0: 0, w: 10, d: 10, level: 0 });
  const graph = {
    nodes: Float32Array.from(nodes),
    edges: Uint32Array.from(edges),
    kinds: Uint8Array.from(kinds),
    upAxis: "y",
    agentHeight: 0.75,
    spacing: 1,
  };
  // Left wing diagonal ~19.8 m (needs 9.9 m separation); its 2 exits are 3 m apart.
  const r = codeCheck(graph, { exits: [left.id(0, 0), left.id(3, 0), right.id(9, 9)], levels: [0] });
  assert.equal(r.storeys[0].checks.find((c) => c.id === "separation").status, "fail");
});

test("P4-02 positive control: two compliant single-exit duplex apartments separated by a party wall still pass", () => {
  const nodes = [], kinds = [], edges = [];
  const unitA = makeWing(nodes, kinds, edges, { x0: 0, z0: 0, w: 10, d: 10, level: 0 });
  const unitB = makeWing(nodes, kinds, edges, { x0: 12, z0: 0, w: 10, d: 10, level: 0 });
  const graph = {
    nodes: Float32Array.from(nodes),
    edges: Uint32Array.from(edges),
    kinds: Uint8Array.from(kinds),
    upAxis: "y",
    agentHeight: 0.75,
    spacing: 1,
  };
  const r = codeCheck(graph, { exits: [unitA.id(0, 0), unitB.id(9, 0)], levels: [0] });
  assert.equal(r.storeys[0].checks.find((c) => c.id === "exits").status, "pass");
  assert.equal(r.storeys[0].checks.find((c) => c.id === "separation").status, "n/a");
});

test("P4-02 edge case: wing with 0 exits beside a 2-exit wing does not pass exits check", () => {
  const nodes = [], kinds = [], edges = [];
  const left = makeWing(nodes, kinds, edges, { x0: 0, z0: 0, w: 10, d: 10, level: 0 });
  makeWing(nodes, kinds, edges, { x0: 15, z0: 0, w: 10, d: 10, level: 0 });
  const graph = {
    nodes: Float32Array.from(nodes),
    edges: Uint32Array.from(edges),
    kinds: Uint8Array.from(kinds),
    upAxis: "y",
    agentHeight: 0.75,
    spacing: 1,
  };
  const r = codeCheck(graph, { exits: [left.id(0, 0), left.id(9, 9)], levels: [0] });
  const exitStatus = r.storeys[0].checks.find((c) => c.id === "exits").status;
  assert.notEqual(exitStatus, "pass", "a storey with an unreached wing must not report exits pass");
});

// ---------------------------------------------------------------------------
// 2. P4-03 (codeCheck.js): Missing or zero door width can give Pass
// ---------------------------------------------------------------------------
test("P4-03: zero exit door width fails and missing width gives cannot tell", () => {
  const nodes = [], kinds = [], edges = [];
  const g = makeWing(nodes, kinds, edges, { x0: 0, z0: 0, w: 6, d: 2, level: 0 });
  const graph = {
    nodes: Float32Array.from(nodes),
    edges: Uint32Array.from(edges),
    kinds: Uint8Array.from(kinds),
    upAxis: "y",
    agentHeight: 0.75,
    spacing: 1,
  };
  const opts = { exits: [g.id(0, 0)], levels: [0] };
  assert.equal(codeCheck(graph, { ...opts, exitDoors: [{ widthM: 0 }] }).doors.status, "fail");
  assert.equal(codeCheck(graph, { ...opts, exitDoors: [{ widthM: 0.9 }, { widthM: 0 }] }).doors.status, "fail");
  assert.equal(codeCheck(graph, { ...opts, exitDoors: [{ leafM: 0, widthM: 1.0 }] }).doors.status, "fail");
  assert.equal(codeCheck(graph, { ...opts, exitDoors: [{ widthM: 0.9 }, { widthM: null }] }).doors.status, "cannot tell");
  assert.equal(codeCheck(graph, { ...opts, exitDoors: [{ widthM: 0.9 }, { widthM: undefined }] }).doors.status, "cannot tell");
  assert.equal(codeCheck(graph, { ...opts, exitDoors: [{ widthM: 0.7 }, { widthM: null }] }).doors.status, "fail");
  assert.equal(codeCheck(graph, { ...opts, exitDoors: [{ widthM: 0.9 }, { leafM: 0.85, widthM: 1.7 }] }).doors.status, "pass");
});

// ---------------------------------------------------------------------------
// 3. P710-01 (accessAudit.js): Wheelchair audit narrow door in wide opening
// ---------------------------------------------------------------------------
function makeCorridorTwoRooms({ corridorDepth = 2.0, openWidthB = 1.2, doorWidthB = 0.7 } = {}) {
  const zW0 = corridorDepth;
  const zW1 = corridorDepth + 0.2;
  const halfB = openWidthB / 2;
  const walls = [
    box3(-0.2, 0, -0.2, 12.2, 3, 0),
    box3(-0.2, 0, zW1 + 4, 12.2, 3, zW1 + 4.2),
    box3(-0.2, 0, 0, 0, 3, zW1 + 4),
    box3(12, 0, 0, 12.2, 3, zW1 + 4),
    // Partition wall between corridor and rooms: Room B opening centred at x = 4, Room A opening 0.90 m at x = 9.5
    box3(0, 0, zW0, 4 - halfB, 3, zW1),
    box3(4 + halfB, 0, zW0, 9.05, 3, zW1),
    box3(9.95, 0, zW0, 12, 3, zW1),
    // Wall dividing Room B (left) from Room A (right)
    box3(7, 0, zW1, 7.2, 3, zW1 + 4),
  ];
  const floors = [box3(-0.5, -0.2, -0.5, 12.5, 0, zW1 + 4.5)];
  const rooms = [
    roomRect("Corridor", 0, 0, 12, zW0),
    roomRect("Room B", 0, zW1, 7, zW1 + 4),
    roomRect("Room A", 7.2, zW1, 12, zW1 + 4),
  ];
  const R = storeyRaster(
    { floors, walls },
    { level: 0, seeds: [[0.5, corridorDepth / 2], [11.5, corridorDepth / 2], [3.5, zW1 + 2], [9.5, zW1 + 2]], rooms, cell: 0.05 },
  );
  const doors = [
    { x: 4, y: zW0 + 0.1, width: doorWidthB, label: "Door B" },
    { x: 9.5, y: zW0 + 0.1, width: 0.9, label: "Door A" },
  ];
  return { R, rooms, doors, cy: corridorDepth / 2 };
}

test("P710-01: narrow declared door in wide rough opening blocks wheelchair without falling back to opening width", () => {
  // 0.70 m door inside a 1.20 m rough opening (clearance 0.60 m > passage/2 = 0.4575 m)
  const { R, rooms, doors, cy } = makeCorridorTwoRooms({ corridorDepth: 2.0, openWidthB: 1.2, doorWidthB: 0.7 });
  const out = auditStorey(R, {
    profile: "icc",
    rooms,
    doors,
    entrances: [{ x: 0.5, y: cy, label: "Exit" }],
    ways: [{ x: 0.5, y: cy, kind: "exit", label: "Exit" }],
    required: 1,
  });
  assert.equal(out.rooms.onFoot, 3);
  assert.equal(out.rooms.byChair, 2, "wheelchair must reach Corridor and Room A, NOT Room B");
  assert.ok(!out.reached.chair.has(1), "Room B behind 0.70 m door in 1.20 m opening must not be reached");
  assert.ok(out.issues.some((i) => i.name === "Room B" && i.kind === "Door too narrow"));
  assert.ok(out.act.some((a) => a.kind === "Widen door" && a.label === "Door B" && a.gain === 1));
});

test("P710-01 edge cases: 2.0 m rough opening with 0.70 m door and 0 m door both block; adjacent 1.0 m corridor stays passable", () => {
  // Wide 2.0 m double-door rough opening with narrow 0.70 m leaf
  const wide = makeCorridorTwoRooms({ corridorDepth: 2.0, openWidthB: 2.0, doorWidthB: 0.7 });
  const outWide = auditStorey(wide.R, {
    profile: "icc",
    rooms: wide.rooms,
    doors: wide.doors,
    entrances: [{ x: 0.5, y: wide.cy }],
    ways: [{ x: 0.5, y: wide.cy, kind: "exit" }],
    required: 1,
  });
  assert.ok(!outWide.reached.chair.has(1), "wheelchair must not skirt around a 0.6 m disc inside a 2.0 m rough opening");

  // Explicit 0 m door width must not fall back to measured opening width
  const zero = makeCorridorTwoRooms({ corridorDepth: 2.0, openWidthB: 1.2, doorWidthB: 0 });
  const outZero = auditStorey(zero.R, {
    profile: "icc",
    rooms: zero.rooms,
    doors: zero.doors,
    entrances: [{ x: 0.5, y: zero.cy }],
    ways: [{ x: 0.5, y: zero.cy, kind: "exit" }],
    required: 1,
  });
  assert.ok(!outZero.reached.chair.has(1), "explicit 0 m door must block wheelchair");

  // Adversarial positive control: legal 1.0 m ICC corridor beside a 0.70 m closet door
  // (door centre at z = 1.10 is 0.60 m = DOOR_REACH from corridor centreline z = 0.50).
  const narrowCorr = makeCorridorTwoRooms({ corridorDepth: 1.0, openWidthB: 0.7, doorWidthB: 0.7 });
  const outCorr = auditStorey(narrowCorr.R, {
    profile: "icc",
    rooms: narrowCorr.rooms,
    doors: narrowCorr.doors,
    entrances: [{ x: 0.5, y: narrowCorr.cy }],
    ways: [{ x: 0.5, y: narrowCorr.cy, kind: "exit" }],
    required: 1,
  });
  assert.ok(!outCorr.reached.chair.has(1), "closet behind 0.70 m door stays blocked");
  assert.ok(outCorr.reached.chair.has(2), "0.70 m side door must NOT block the adjacent 1.0 m corridor to Room A");
});

// ---------------------------------------------------------------------------
// 4. P710-02 (accessAudit.js): Unmeasured stair must never count as refuge
// ---------------------------------------------------------------------------
test("P710-02: unmeasured stair is never credited as a refuge and yields cannot tell instead of pass or false fail", () => {
  const { R, rooms, doors, cy } = makeCorridorTwoRooms({ corridorDepth: 2.0, openWidthB: 0.9, doorWidthB: 0.9 });
  const unknown = auditStorey(R, {
    profile: "icc",
    rooms,
    doors,
    entrances: [{ x: 0.5, y: cy }],
    ways: [
      { x: 0.5, y: cy, kind: "exit", label: "Exit" },
      { x: 11.5, y: cy, kind: "stair", width: null, label: "Stair U" },
    ],
    required: 2,
  });
  assert.ok(unknown.egress.length > 0);
  for (const e of unknown.egress) {
    assert.equal(e.refuges, 0, "unmeasured stair must not be credited as a refuge");
    assert.equal(e.unmeasuredStairs, 1);
    assert.equal(e.count, 1);
    assert.equal(e.ok, false);
    assert.equal(e.status, "cannot tell", "unknown width that could meet required must report cannot tell");
  }
  assert.ok(unknown.issues.some((i) => i.kind === "Stair width not measured"));

  // Narrow measured stair still reports fail (not cannot tell)
  const narrow = auditStorey(R, {
    profile: "icc",
    rooms,
    doors,
    entrances: [{ x: 0.5, y: cy }],
    ways: [
      { x: 0.5, y: cy, kind: "exit", label: "Exit" },
      { x: 11.5, y: cy, kind: "stair", width: 1.0, label: "Stair N" },
    ],
    required: 2,
  });
  for (const e of narrow.egress) {
    assert.equal(e.status, "fail");
    assert.equal(e.ok, false);
  }

  // Wide measured stair + unmeasured stair still passes when required = 2
  const wide = auditStorey(R, {
    profile: "icc",
    rooms,
    doors,
    entrances: [{ x: 0.5, y: cy }],
    ways: [
      { x: 0.5, y: cy, kind: "exit", label: "Exit" },
      { x: 11.5, y: cy, kind: "stair", width: 1.3, label: "Stair W" },
      { x: 6.0, y: cy, kind: "stair", width: undefined, label: "Stair U" },
    ],
    required: 2,
  });
  for (const e of wide.egress) {
    assert.equal(e.refuges, 1);
    assert.equal(e.unmeasuredStairs, 1);
    assert.equal(e.status, "pass");
    assert.equal(e.ok, true);
  }
});

// ---------------------------------------------------------------------------
// 5. P4-01 (codeCheck.js & egressMap.js): Dead-end stair does not count as exit
// ---------------------------------------------------------------------------
test("P4-01: 3-storey building where Storey 2 has 1 stair down and 1 up-only stair counts 1 exit on Storey 2", () => {
  // 3 storeys (0, 3.5, 7 m), each 20 x 16 m (320 m2 -> 36 occupants > 29, so Storey 2 needs 2 exits).
  // Ground exit door at (0, 0). Stair A (x=1, z=0) joins Ground <-> Storey 2.
  // Stair B (x=18, z=15) joins Storey 2 <-> Storey 3 ONLY (Storey 3 has no other exit).
  const nodes = [], kinds = [], edges = [];
  const s0 = makeWing(nodes, kinds, edges, { x0: 0, z0: 0, w: 20, d: 16, level: 0 });
  const s1 = makeWing(nodes, kinds, edges, { x0: 0, z0: 0, w: 20, d: 16, level: 3.5 });
  const s2 = makeWing(nodes, kinds, edges, { x0: 0, z0: 0, w: 20, d: 16, level: 7.0 });

  const stairA = nodes.length / 3;
  nodes.push(1, 2.5, 0);
  kinds.push(KIND_STAIR);
  edges.push(s0.id(1, 0), stairA, stairA, s1.id(1, 0));

  const stairB = nodes.length / 3;
  nodes.push(18, 6.0, 15);
  kinds.push(KIND_STAIR);
  edges.push(s1.id(18, 15), stairB, stairB, s2.id(18, 15));

  const graph = {
    nodes: Float32Array.from(nodes),
    edges: Uint32Array.from(edges),
    kinds: Uint8Array.from(kinds),
    upAxis: "y",
    agentHeight: 0.75,
    spacing: 1,
  };
  const r = codeCheck(graph, { exits: [s0.id(0, 0)], levels: [0, 3.5, 7.0] });
  assert.equal(r.storeys[1].exits, 1, "Storey 2 must count only Stair A, not up-only Stair B");
  assert.equal(r.storeys[1].checks.find((c) => c.id === "exits").status, "fail");
  assert.equal(r.storeys[2].exits, 1, "Storey 3 can descend Stair B -> Storey 2 -> Stair A -> Ground");
  assert.ok(Number.isFinite(r.storeys[2].maxTravel));
});

test("P4-01: upper storeys joined only by a dead-end stair with no path to any final exit report 0 exits and Infinity in egressMap", () => {
  const nodes = [], kinds = [], edges = [];
  const s0 = makeWing(nodes, kinds, edges, { x0: 0, z0: 0, w: 6, d: 4, level: 0 });
  const s1 = makeWing(nodes, kinds, edges, { x0: 0, z0: 0, w: 6, d: 4, level: 3.5 });
  const s2 = makeWing(nodes, kinds, edges, { x0: 0, z0: 0, w: 6, d: 4, level: 7.0 });
  // Stair joins Storey 2 <-> Storey 3 only; neither touches Ground.
  const deadStair = nodes.length / 3;
  nodes.push(5, 6.0, 0);
  kinds.push(KIND_STAIR);
  edges.push(s1.id(5, 0), deadStair, deadStair, s2.id(5, 0));

  const graph = {
    nodes: Float32Array.from(nodes),
    edges: Uint32Array.from(edges),
    kinds: Uint8Array.from(kinds),
    upAxis: "y",
    agentHeight: 0.75,
    spacing: 1,
  };
  const r = codeCheck(graph, { exits: [s0.id(0, 0)], levels: [0, 3.5, 7.0] });
  assert.equal(r.storeys[1].exits, 0);
  assert.equal(r.storeys[2].exits, 0);
  assert.equal(r.storeys[1].checks.find((c) => c.id === "exits").status, "fail");
  assert.equal(r.storeys[2].checks.find((c) => c.id === "exits").status, "fail");

  const base = prepareEgress(graph, { exits: [s0.id(0, 0)], levels: [0, 3.5, 7.0] });
  const field = exitField(base);
  assert.equal(field.dist[s1.id(0, 0)], Infinity, "egressMap must leave dead-end Storey 2 at Infinity");
  assert.equal(field.dist[s2.id(0, 0)], Infinity, "egressMap must leave dead-end Storey 3 at Infinity");
});

// ---------------------------------------------------------------------------
// 6. P3-01 (egressMap.js roomWorst): Unreached node overwritten by finite distance
// ---------------------------------------------------------------------------
test("P3-01: room with both unreached and reached nodes always reports Infinity regardless of node order", () => {
  for (const unreachedFirst of [true, false]) {
    const nodes = [], kinds = [], edges = [];
    // Pocket A (unreached) at x = 0..2; Pocket B (reached from exit at x = 8) at x = 6..8.
    // Both lie inside the same named IfcSpace (x = 0..8, z = 0..2).
    if (unreachedFirst) {
      for (let x = 0; x <= 2; x += 1) {
        nodes.push(x, 0.75, 1);
        kinds.push(KIND_FLOOR);
        if (x > 0) edges.push(x - 1, x);
      }
      const b0 = nodes.length / 3;
      for (let x = 6; x <= 8; x += 1) {
        nodes.push(x, 0.75, 1);
        kinds.push(x === 8 ? KIND_DOOR : KIND_FLOOR);
        if (x > 6) edges.push(b0 + (x - 6) - 1, b0 + (x - 6));
      }
    } else {
      for (let x = 6; x <= 8; x += 1) {
        nodes.push(x, 0.75, 1);
        kinds.push(x === 8 ? KIND_DOOR : KIND_FLOOR);
        if (x > 6) edges.push(x - 6 - 1, x - 6);
      }
      const a0 = nodes.length / 3;
      for (let x = 0; x <= 2; x += 1) {
        nodes.push(x, 0.75, 1);
        kinds.push(KIND_FLOOR);
        if (x > 0) edges.push(a0 + x - 1, a0 + x);
      }
    }
    const exitNode = unreachedFirst ? 5 : 2;
    const graph = {
      nodes: Float32Array.from(nodes),
      edges: Uint32Array.from(edges),
      kinds: Uint8Array.from(kinds),
      upAxis: "y",
      agentHeight: 0.75,
      spacing: 1,
    };
    const map = egressMap(graph, { exits: [exitNode], levels: [0], rooms: [roomRect("Split Room", -0.5, 0, 8.5, 2)], limit: 60 });
    assert.equal(map.rooms.length, 1);
    assert.equal(map.rooms[0].dist, Infinity, `unreachedFirst=${unreachedFirst} must keep dist=Infinity`);
    assert.equal(map.rooms[0].unreached, 3);
    assert.equal(map.rooms[0].maxReachedDist, 2);
  }
});

// ---------------------------------------------------------------------------
// 7. P3-02 (egressMap.js commonPaths): Cross-storey inter-exit distance borrowing
// ---------------------------------------------------------------------------
test("P3-02: commonPaths measures inter-exit distance on the node's own storey only", () => {
  // 3 storeys (0, 3.5, 7 m), 2 full-height stairs (Stair 1 and Stair 2) reaching Ground exits.
  // On Storey 2 (3.5 m): Stair 1 at x = 0 and Stair 2 at x = 20 are joined by a 20 m two-way corridor.
  // On Storey 3 (7.0 m): Stair 1 and Stair 2 are joined by a 4 m detour shortcut.
  const nodes = [], kinds = [], edges = [];
  const add = (x, y, z, k = KIND_FLOOR) => {
    const id = nodes.length / 3;
    nodes.push(x, y, z);
    kinds.push(k);
    return id;
  };
  // Ground exits at x = 0 and x = 20
  const g0 = add(0, 0.75, 0, KIND_DOOR);
  const g1 = add(20, 0.75, 0, KIND_DOOR);

  // Storey 2: 20 m corridor x = 0..20
  const s2 = [];
  for (let x = 0; x <= 20; x += 1) {
    s2.push(add(x, 4.25, 0));
    if (x > 0) edges.push(s2[x - 1], s2[x]);
  }
  // Storey 3: Stair 1 enters at x = 0, Stair 2 enters at x = 20, joined via 4 short hops of 1 m each (length 4 m)
  const s3a = add(0, 7.75, 0);
  const s3m1 = add(1, 7.75, 0);
  const s3m2 = add(2, 7.75, 0);
  const s3m3 = add(3, 7.75, 0);
  const s3b = add(4, 7.75, 0);
  edges.push(s3a, s3m1, s3m1, s3m2, s3m2, s3m3, s3m3, s3b);

  // Stair 1: g0 <-> s2[0] <-> s3a
  const st1a = add(0, 2.5, 0, KIND_STAIR);
  const st1b = add(0, 6.0, 0, KIND_STAIR);
  edges.push(g0, st1a, st1a, s2[0], s2[0], st1b, st1b, s3a);

  // Stair 2: g1 <-> s2[20] <-> s3b (note horizontal link at top of Stair 2 to keep piece connected)
  const st2a = add(20, 2.5, 0, KIND_STAIR);
  const st2b = add(20, 6.0, 0, KIND_STAIR);
  const st2c = add(4, 6.0, 0, KIND_STAIR);
  edges.push(g1, st2a, st2a, s2[20], s2[20], st2b, st2b, st2c, st2c, s3b);

  const graph = {
    nodes: Float32Array.from(nodes),
    edges: Uint32Array.from(edges),
    kinds: Uint8Array.from(kinds),
    upAxis: "y",
    agentHeight: 0.75,
    spacing: 1,
  };
  const base = prepareEgress(graph, { exits: [g0, g1], levels: [0, 3.5, 7.0] });
  const cp = commonPaths(base);
  // Midpoint of Storey 2's 20 m two-way corridor has dA = 10, dB = 10, dAB_storey2 = 20 -> common path = 0 m!
  // Before fix, between borrowed dAB_storey3 = 4 m and reported (10 + 10 - 4) / 2 = 8 m.
  assert.ok(cp[s2[10]] < 1e-6, `Storey 2 midpoint common path should be 0 m, got ${cp[s2[10]]}`);
});

// ---------------------------------------------------------------------------
// 8. P3-03 (egressMap.js criticalDoors): Wall-blocked edges & 2-room exit doors
// ---------------------------------------------------------------------------
test("P3-03: criticalDoors ignores blocked edges and catches exit doors touching two rooms (interior + porch)", () => {
  // Part A: Wall-blocked edge on a 2nd door must not hide the real single door into Office.
  // Corridor (room 0) has exit door dExit; Office (room 1) connects to Corridor via open door dOpen
  // and has a blocked edge through dBlocked.
  {
    const nodes = Float32Array.from([
      0, 0.75, 0, // 0: exit door (corridor)
      2, 0.75, 0, // 1: corridor
      2, 0.75, 2, // 2: dOpen
      2, 0.75, 4, // 3: office
      4, 0.75, 2, // 4: dBlocked
    ]);
    const edges = Uint32Array.from([0, 1, 1, 2, 2, 3, 1, 4, 4, 3]);
    const blocked = Uint8Array.from([0, 0, 0, 0, 1]); // edge 4-3 is wall-blocked!
    const kinds = Uint8Array.from([KIND_DOOR, KIND_FLOOR, KIND_DOOR, KIND_FLOOR, KIND_DOOR]);
    const rooms = [roomRect("Corridor", -1, -1, 5, 1), roomRect("Office", 1, 3, 5, 5)];
    const graph = { nodes, edges, blocked, kinds, upAxis: "y", agentHeight: 0.75, spacing: 1 };
    const base = prepareEgress(graph, { exits: [0], levels: [0], rooms });
    const crit = criticalDoors(base);
    assert.ok(crit.doors.some((d) => d.door === 2 && d.names.includes("Office")), "dOpen must be critical when dBlocked is wall-blocked");
  }

  // Part B: Exterior exit door touching Interior (room 0) AND Exterior Porch (room 1)
  // Case B1: Porch has no other exit -> dExit is critical for both Interior and Porch.
  {
    const nodes = Float32Array.from([
      0, 0.75, 0, // 0: Interior
      2, 0.75, 0, // 1: dExit (KIND_DOOR, in exits)
      4, 0.75, 0, // 2: Porch
    ]);
    const edges = Uint32Array.from([0, 1, 1, 2]);
    const kinds = Uint8Array.from([KIND_FLOOR, KIND_DOOR, KIND_FLOOR]);
    const rooms = [roomRect("Interior", -1, -1, 1, 1), roomRect("Porch", 3, -1, 5, 1)];
    const graph = { nodes, edges, kinds, upAxis: "y", agentHeight: 0.75, spacing: 1 };
    const base = prepareEgress(graph, { exits: [1], levels: [0], rooms });
    const crit = criticalDoors(base);
    assert.ok(crit.doors.some((d) => d.door === 1 && d.names.includes("Interior")), "exit door between Interior and Porch must be critical");
  }

  // Case B2 (triangle trap): Porch ALSO has a second exit to OUT -> dExit is STILL the only way out for Interior!
  {
    const nodes = Float32Array.from([
      0, 0.75, 0, // 0: Interior
      2, 0.75, 0, // 1: dExit (KIND_DOOR, in exits)
      4, 0.75, 0, // 2: Porch
      6, 0.75, 0, // 3: dPorch (KIND_DOOR, in exits)
    ]);
    const edges = Uint32Array.from([0, 1, 1, 2, 2, 3]);
    const kinds = Uint8Array.from([KIND_FLOOR, KIND_DOOR, KIND_FLOOR, KIND_DOOR]);
    const rooms = [roomRect("Interior", -1, -1, 1, 1), roomRect("Porch", 3, -1, 5, 1)];
    const graph = { nodes, edges, kinds, upAxis: "y", agentHeight: 0.75, spacing: 1 };
    const base = prepareEgress(graph, { exits: [1, 3], levels: [0], rooms });
    const crit = criticalDoors(base);
    const hit = crit.doors.find((d) => d.door === 1);
    assert.ok(hit, "dExit must still be critical for Interior when Porch has another exit");
    assert.deepEqual(hit.names, ["Interior"], "only Interior is cut off when dExit is blocked");
  }
});

// ---------------------------------------------------------------------------
// 9. P3-04 (crowd.js): wallFace and landing nodes excluded from start places
// ---------------------------------------------------------------------------
test("P3-04: simulateCrowd excludes wallFace and landing nodes from people count and unreached count", () => {
  // Synthetic corridor with regular floor nodes + wallFace nodes + landing nodes (both reached and unreached).
  const nodes = [], kinds = [], edges = [], wallFace = [], landing = [];
  // 16 regular floor nodes (4 m2 at 0.5 m spacing) + 1 exit door at x = -0.5
  for (let i = 0; i < 16; i += 1) {
    nodes.push(i * 0.5, 0.75, 0);
    kinds.push(KIND_FLOOR);
    wallFace.push(0);
    landing.push(0);
    if (i > 0) edges.push(i - 1, i);
  }
  const exitNode = nodes.length / 3;
  nodes.push(-0.5, 0.75, 0);
  kinds.push(KIND_DOOR);
  wallFace.push(0);
  landing.push(0);
  edges.push(exitNode, 0);

  // Add 16 reached wallFace nodes and 8 reached landing nodes (walkable, connected to node 0)
  for (let i = 0; i < 16; i += 1) {
    const id = nodes.length / 3;
    nodes.push(i * 0.5, 0.75, 0.25);
    kinds.push(KIND_FLOOR);
    wallFace.push(1);
    landing.push(0);
    edges.push(i, id);
  }
  for (let i = 0; i < 8; i += 1) {
    const id = nodes.length / 3;
    nodes.push(i * 0.5, 1.5, 0.5);
    kinds.push(KIND_FLOOR);
    wallFace.push(0);
    landing.push(1);
    edges.push(i, id);
  }
  // Add 4 unreached wallFace + 4 unreached landing nodes (disconnected)
  for (let i = 0; i < 4; i += 1) {
    nodes.push(20 + i * 0.5, 0.75, 0);
    kinds.push(KIND_FLOOR);
    wallFace.push(1);
    landing.push(0);
  }
  for (let i = 0; i < 4; i += 1) {
    nodes.push(25 + i * 0.5, 1.5, 0);
    kinds.push(KIND_FLOOR);
    wallFace.push(0);
    landing.push(1);
  }
  const graph = {
    nodes: Float32Array.from(nodes),
    edges: Uint32Array.from(edges),
    kinds: Uint8Array.from(kinds),
    wallFace: Uint8Array.from(wallFace),
    landing: Uint8Array.from(landing),
    spacing: 0.5,
    agentHeight: 0.75,
    upAxis: "y",
  };
  const out = simulateCrowd(graph, { exits: [exitNode], occupantArea: 1.0, seed: 1 });
  // 16 regular floor cells * 0.25 m2 / 1.0 m2 = 4 people (before fix: (16 + 16 + 8) * 0.25 = 10 people)
  assert.equal(out.people, 4, "wallFace and landing nodes must not inflate crowd size");
  assert.equal(out.unreached, 0, "unreached wallFace and landing nodes must not inflate unreached count");
  assert.equal(out.trapped, 0);

  // Also verify buildLatticeGraph with hugWalls true vs false produces the same headcount.
  const rectZ = (x0, y0, x1, y1, z) => ({
    positions: Float32Array.from([x0, y0, z, x1, y0, z, x1, y1, z, x0, y1, z]),
    indices: Uint32Array.from([0, 1, 2, 0, 2, 3]),
  });
  const boxZ = (x0, y0, z0, x1, y1, z1) => {
    const c = [];
    for (const z of [z0, z1]) for (const [x, y] of [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]) c.push(x, y, z);
    const f = [[0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6], [0, 4, 5], [0, 5, 1], [1, 5, 6], [1, 6, 2], [2, 6, 7], [2, 7, 3], [3, 7, 4], [3, 4, 0]];
    return { positions: Float32Array.from(c), indices: Uint32Array.from(f.flat()) };
  };
  const common = {
    floors: [rectZ(0, 0, 10, 2, 0)],
    walls: [boxZ(-0.2, -0.2, 0, 10.2, 0.1, 3), boxZ(-0.2, 1.9, 0, 10.2, 2.2, 3)],
    upAxis: "z",
    spacing: 0.5,
    agentHeight: 0,
  };
  const plain = buildLatticeGraph({ ...common, hugWalls: false });
  const hugged = buildLatticeGraph({ ...common, hugWalls: true });
  assert.ok(hugged.stats.wallFaceNodes > 10);
  const toG = (b) => ({ nodes: b.points, edges: b.edges, kinds: b.kinds, wallFace: b.wallFace, landing: b.landing, blocked: b.blocked, spacing: b.spacing, agentHeight: 0, upAxis: "z" });
  const cPlain = simulateCrowd(toG(plain), { exits: [0], occupantArea: 2.0, seed: 1 });
  const cHug = simulateCrowd(toG(hugged), { exits: [0], occupantArea: 2.0, seed: 1 });
  assert.equal(cHug.people, cPlain.people, "hugWalls must not change simulateCrowd occupant count");
});

// ---------------------------------------------------------------------------
// 10. P4-04 (workflowMode.js pickAutoPoints): Passes coordinates to findRoute
// ---------------------------------------------------------------------------
test("P4-04: pickAutoPoints passes [x,y,z] coordinates to findRoute and selects the shortest reachable exit", () => {
  // Corridor x = 0..20: farExit at x = 0 (listed first), nearExit at x = 20 (listed second).
  // Existing start is at x = 18 -> shortest reachable exit is nearExit (2 m), NOT farExit (18 m).
  const nodes = [], kinds = [], edges = [];
  for (let x = 0; x <= 20; x += 1) {
    nodes.push(x, 0.75, 0);
    kinds.push(x === 0 || x === 20 ? KIND_DOOR : KIND_FLOOR);
    if (x > 0) edges.push(x - 1, x);
  }
  const graph = {
    nodes: Float32Array.from(nodes),
    edges: Uint32Array.from(edges),
    kinds: Uint8Array.from(kinds),
    upAxis: "y",
  };
  const picked = pickAutoPoints(graph, { final: [0, 20] }, { existing: { start: [18, 0.75, 0] } });
  assert.deepEqual(picked.exit, [20, 0.75, 0], "must pick nearest reachable exit (x = 20), not exitList[0] (x = 0)");

  // Also test the existing-exit branch: with route properly computed along x = 10..20,
  // guidedOrigin picks the ignition candidate near the route (x = 15), not the distant candidate (x = 2).
  const pickedExisting = pickAutoPoints(
    graph,
    { final: [0, 20] },
    {
      existing: { start: [10, 0.75, 0], exit: [20, 0.75, 0] },
      candidates: [
        { position: [2, 0.75, 0] },
        { position: [15, 0.75, 0] },
      ],
    },
  );
  assert.deepEqual(pickedExisting.fire, [15, 0.75, 0], "existing-exit branch must pass real route to guidedOrigin");
});

// ===========================================================================
// Second round of corrections
// ===========================================================================

test("exit rules 1: outdoor paving or courtyard past final exit doors never merges two indoor wings; sound building with paving passes", () => {
  const buildTwoWings = ({ outdoor = false, flagExterior = false, courtyard = false } = {}) => {
    const nodes = [], kinds = [], edges = [], ext = [];
    const wing = (x0, w, d, z0 = 0, e = 0) => {
      const b = nodes.length / 3;
      const id = (x, z) => b + z * w + x;
      for (let z = 0; z < d; z += 1) {
        for (let x = 0; x < w; x += 1) {
          nodes.push(x0 + x, 0.75, z0 + z);
          kinds.push(KIND_FLOOR);
          ext.push(e);
          if (x) edges.push(id(x - 1, z), id(x, z));
          if (z) edges.push(id(x, z - 1), id(x, z));
        }
      }
      return id;
    };
    const A = wing(0, 20, 25);
    const B = wing(30, 20, 25);
    const door = (x, z) => {
      nodes.push(x, 0.75, z);
      kinds.push(KIND_DOOR);
      ext.push(0);
      return nodes.length / 3 - 1;
    };
    if (courtyard) {
      // Two wings opening inward onto a shared central courtyard x = 21..28, z = 5..20
      const dA = door(20, 12);
      const dB = door(29, 12);
      const C = wing(21, 8, 15, 5, flagExterior ? 1 : 0);
      edges.push(A(19, 12), dA, dA, C(0, 7), B(0, 12), dB, dB, C(7, 7));
      const g = { nodes: Float32Array.from(nodes), edges: Uint32Array.from(edges), kinds: Uint8Array.from(kinds), blocked: new Uint8Array(edges.length / 2), spacing: 1, upAxis: "y", agentHeight: 0.75 };
      if (flagExterior) g.exterior = Uint8Array.from(ext);
      return [g, [dA, dB]];
    }
    const a = door(10, -1);
    const b = door(40, -1);
    edges.push(A(10, 0), a, B(10, 0), b);
    if (outdoor) {
      const O = wing(0, 50, 3, -4, 1);
      edges.push(a, O(10, 2), b, O(40, 2));
    }
    const g = { nodes: Float32Array.from(nodes), edges: Uint32Array.from(edges), kinds: Uint8Array.from(kinds), blocked: new Uint8Array(edges.length / 2), spacing: 1, upAxis: "y", agentHeight: 0.75 };
    if (flagExterior) g.exterior = Uint8Array.from(ext);
    return [g, [a, b]];
  };

  for (const cfg of [
    { outdoor: false, flagExterior: false },
    { outdoor: true, flagExterior: false },
    { outdoor: true, flagExterior: true },
    { courtyard: true, flagExterior: false },
    { courtyard: true, flagExterior: true },
  ]) {
    const [g, ex] = buildTwoWings(cfg);
    const r = codeCheck(g, { exits: ex, levels: [0], exitDoors: [{ widthM: 0.9 }, { widthM: 0.9 }] });
    assert.equal(r.storeys[0].checks.find((c) => c.id === "exits").status, "fail", `exits must fail for ${JSON.stringify(cfg)}`);
  }

  // Sound single building (500 m2, 2 well-separated exits) surrounded by exterior paving must still pass.
  const nodes = [], kinds = [], edges = [], ext = [];
  const block = (x0, w, d, z0, e) => {
    const b = nodes.length / 3;
    const id = (x, z) => b + z * w + x;
    for (let z = 0; z < d; z += 1) {
      for (let x = 0; x < w; x += 1) {
        nodes.push(x0 + x, 0.75, z0 + z);
        kinds.push(KIND_FLOOR);
        ext.push(e);
        if (x) edges.push(id(x - 1, z), id(x, z));
        if (z) edges.push(id(x, z - 1), id(x, z));
      }
    }
    return id;
  };
  const hall = block(0, 25, 20, 0, 0);
  const paving = block(-5, 35, 3, -4, 1);
  const d1 = nodes.length / 3; nodes.push(0, 0.75, -1); kinds.push(KIND_DOOR); ext.push(0);
  const d2 = nodes.length / 3; nodes.push(24, 0.75, -1); kinds.push(KIND_DOOR); ext.push(0);
  edges.push(hall(0, 0), d1, d1, paving(5, 2), hall(24, 0), d2, d2, paving(29, 2));
  const soundG = {
    nodes: Float32Array.from(nodes),
    edges: Uint32Array.from(edges),
    kinds: Uint8Array.from(kinds),
    exterior: Uint8Array.from(ext),
    blocked: new Uint8Array(edges.length / 2),
    spacing: 1,
    upAxis: "y",
    agentHeight: 0.75,
  };
  const soundR = codeCheck(soundG, { exits: [d1, d2], levels: [0], exitDoors: [{ widthM: 0.9 }, { widthM: 0.9 }] });
  assert.equal(soundR.storeys[0].parts.length, 1, "outdoor paving is not judged as an indoor part");
  assert.equal(soundR.storeys[0].checks.find((c) => c.id === "exits").status, "pass");
  assert.equal(soundR.storeys[0].checks.find((c) => c.id === "separation").status, "pass");
});

test("exit rules 2: estimated door widths give fail below limit (0.76 m), cannot tell in between (0.915 m), and pass above (1.01 m) in codeCheck and accessAudit", () => {
  // codeCheck exit-door check with clearWidth() (0.14 m deduction unchanged).
  const nodes = [], kinds = [], edges = [];
  const g = makeWing(nodes, kinds, edges, { x0: 0, z0: 0, w: 6, d: 2, level: 0 });
  const graph = { nodes: Float32Array.from(nodes), edges: Uint32Array.from(edges), kinds: Uint8Array.from(kinds), upAxis: "y", agentHeight: 0.75, spacing: 1 };
  const makeDoor = (frame) => ({ ...clearWidth(frame, "SINGLE_SWING_LEFT"), overallWidthM: frame });
  const r915 = codeCheck(graph, { exits: [g.id(0, 0)], levels: [0], exitDoors: [makeDoor(0.915)] });
  assert.equal(r915.doors.status, "cannot tell", "0.915 m frame (0.775 m est. clear) must yield cannot tell");
  assert.match(r915.doors.text, /0\.915/, "cannot tell text must show the frame width");
  const r760 = codeCheck(graph, { exits: [g.id(0, 0)], levels: [0], exitDoors: [makeDoor(0.76)] });
  assert.equal(r760.doors.status, "fail", "0.76 m frame (< 0.813 m) must fail");
  const r1010 = codeCheck(graph, { exits: [g.id(0, 0)], levels: [0], exitDoors: [makeDoor(1.01)] });
  assert.equal(r1010.doors.status, "pass", "1.01 m frame (0.87 m est. clear) must pass");
  assert.match(r1010.doors.text, /estimated/i, "pass from estimated clear width must be marked estimated");

  // accessAudit wheelchair check: 0.915 m frame -> Room B is "cannot tell" (not reached, not unreachable, 0 high issues).
  const base = makeCorridorTwoRooms({ corridorDepth: 2.0, openWidthB: 1.0, doorWidthB: 0.9 });
  const runWithB = (doorB) =>
    auditStorey(base.R, {
      profile: "icc",
      rooms: base.rooms,
      doors: [{ x: 4, y: 2.1, label: "Door B", ...doorB }, { x: 9.5, y: 2.1, width: 0.9, label: "Door A" }],
      entrances: [{ x: 0.5, y: base.cy }],
      ways: [{ x: 0.5, y: base.cy, kind: "exit" }],
      required: 1,
    });
  const a915 = runWithB({ width: 0.775, frameWidth: 0.915, widthEstimated: true });
  assert.equal(a915.rooms.byChair, 2, "Corridor and Room A reached; Room B not counted as reached");
  assert.equal(a915.rooms.cannotTell, 1, "Room B behind 0.915 m estimated door is cannot tell");
  assert.equal(a915.rooms.unreachable, 0, "Room B is not counted as unreachable");
  assert.ok(a915.reached.cannotTell.has(1));
  assert.equal(a915.issues.filter((i) => i.name === "Room B" && i.severity === "high").length, 0, "no high-severity issue for estimated-width cannot tell");
  assert.ok(a915.issues.some((i) => i.name === "Room B" && i.severity === "medium" && /0\.915/.test(i.measured)));

  const a760 = runWithB({ width: 0.62, frameWidth: 0.76, widthEstimated: true });
  assert.equal(a760.rooms.cannotTell, 0);
  assert.equal(a760.rooms.unreachable, 1);
  assert.ok(a760.issues.some((i) => i.name === "Room B" && i.severity === "high" && i.kind === "Door too narrow"));

  const a1010 = runWithB({ width: 0.87, frameWidth: 1.01, widthEstimated: true });
  assert.equal(a1010.rooms.byChair, 3, "1.01 m frame (0.87 m est. clear >= 0.815 m) reaches all 3 rooms");
  assert.equal(a1010.rooms.cannotTell, 0);
  assert.equal(a1010.issues.filter((i) => i.name === "Room B" && i.severity === "high").length, 0);

  // Geometry-measured door (width: null, raster measures ~0.90 m opening) follows the same rule -> cannot tell.
  const geom90 = makeCorridorTwoRooms({ corridorDepth: 2.0, openWidthB: 0.9, doorWidthB: null });
  const aGeom = auditStorey(geom90.R, {
    profile: "icc",
    rooms: geom90.rooms,
    doors: [{ x: 4, y: 2.1, width: null, label: "Geom B" }, { x: 9.5, y: 2.1, width: 0.9, label: "Door A" }],
    entrances: [{ x: 0.5, y: geom90.cy }],
    ways: [{ x: 0.5, y: geom90.cy, kind: "exit" }],
    required: 1,
  });
  assert.equal(aGeom.rooms.cannotTell, 1, "geometry-measured 0.90 m opening gives cannot tell");
  assert.equal(aGeom.issues.filter((i) => i.name === "Room B" && i.severity === "high").length, 0);
});

test("exit rules 3: stair starting inside its own raster footprint snaps to walkable floor for on-foot reach without seeding from dead-end stubs", () => {
  // Basement hall x = 0..10, z = 0..6, with a stair slab occupying x = 0..2.4, z = 1..3
  // so a stair entrance node at (0.5, 2.0) sits inside R.stair with 0 R.body cells within 0.75 m.
  const walls = [
    box3(-0.2, 0, -0.2, 10.2, 3, 0),
    box3(-0.2, 0, 6.0, 10.2, 3, 6.2),
    box3(-0.2, 0, 0, 0, 3, 6.0),
    box3(10.0, 0, 0, 10.2, 3, 6.0),
  ];
  const floors = [box3(-0.5, -0.2, -0.5, 10.5, 0, 6.5)];
  const stairs = [box3(0.0, 0.1, 1.0, 2.4, 1.5, 3.0)];
  const rooms = [roomRect("Basement Hall", 2.6, 0.2, 9.8, 5.8)];
  const R = storeyRaster({ floors, walls, stairs }, { level: 0, seeds: [[0.5, 5.5], [5, 3], [8, 3]], rooms, cell: 0.05 });
  const snapped = snapStairToBody(R, 0.5, 2.0);
  assert.equal(snapped.snapped, true, "stair node inside R.stair must snap to adjacent R.body");
  const out = auditStorey(R, {
    profile: "icc",
    rooms,
    doors: [],
    entrances: [],
    ways: [{ x: 0.5, y: 2.0, kind: "stair", width: 1.3 }],
    required: 1,
  });
  assert.equal(out.rooms.onFoot, 1, "basement room must be reached on foot from the real stair");
});

test("exit rules 4 (5A): 3-storey building with 1 continuous stair to Ground plus 1 up-only S2-S3 stair counts 1 exit on storeys 2 and 3", () => {
  const nodes = [], kinds = [], edges = [];
  const s0 = makeWing(nodes, kinds, edges, { x0: 0, z0: 0, w: 20, d: 16, level: 0 });
  const s1 = makeWing(nodes, kinds, edges, { x0: 0, z0: 0, w: 20, d: 16, level: 3.5 });
  const s2 = makeWing(nodes, kinds, edges, { x0: 0, z0: 0, w: 20, d: 16, level: 7.0 });
  const stA1 = nodes.length / 3; nodes.push(1, 2.5, 0); kinds.push(KIND_STAIR);
  const stAL = nodes.length / 3; nodes.push(1, 4.25, 0); kinds.push(KIND_STAIR);
  const stA2 = nodes.length / 3; nodes.push(1, 6.0, 0); kinds.push(KIND_STAIR);
  edges.push(s0.id(1, 0), stA1, stA1, stAL, stAL, s1.id(1, 0), stAL, stA2, stA2, s2.id(1, 0));
  const stB = nodes.length / 3; nodes.push(18, 6.0, 15); kinds.push(KIND_STAIR);
  edges.push(s1.id(18, 15), stB, stB, s2.id(18, 15));
  const graph = { nodes: Float32Array.from(nodes), edges: Uint32Array.from(edges), kinds: Uint8Array.from(kinds), upAxis: "y", agentHeight: 0.75, spacing: 1 };
  const r = codeCheck(graph, { exits: [s0.id(0, 0), s0.id(19, 15)], levels: [0, 3.5, 7.0], exitDoors: [{ widthM: 0.9 }, { widthM: 0.9 }] });
  assert.equal(r.storeys[0].exits, 2);
  assert.equal(r.storeys[1].exits, 1, "Storey 2 up-only stair depends on Stair A and must not count");
  assert.equal(r.storeys[2].exits, 1, "Storey 3 stair B depends on Stair A via Storey 2 and must not count");
  assert.equal(r.storeys[1].checks.find((c) => c.id === "exits").status, "fail");
  assert.equal(r.storeys[2].checks.find((c) => c.id === "exits").status, "fail");
  assert.equal(summarizeResults({ codeResult: r }).codePass, false);
});

test("exit rules 5 (4A): one physical stair with two landing nodes sharing group g counts once for measured and unmeasured stairs alike", () => {
  const walls = [box3(-0.2, 0, -0.2, 10.2, 3, 0), box3(-0.2, 0, 4.0, 10.2, 3, 4.2), box3(-0.2, 0, 0, 0, 3, 4.0), box3(10, 0, 0, 10.2, 3, 4.0)];
  const floors = [box3(-0.5, -0.2, -0.5, 10.5, 0, 4.5)];
  const rooms = [roomRect("Hall", 0, 0, 10, 4)];
  const R = storeyRaster({ floors, walls }, { level: 0, seeds: [[1, 2], [5, 2], [9, 2]], rooms, cell: 0.05 });
  const dupWide = auditStorey(R, {
    profile: "icc",
    rooms,
    doors: [],
    entrances: [{ x: 1, y: 2 }],
    ways: [{ x: 8, y: 1.75, g: 0, kind: "stair", width: 1.3 }, { x: 8, y: 2.25, g: 0, kind: "stair", width: 1.3 }],
    required: 2,
  });
  assert.equal(dupWide.egress[0].refuges, 1);
  assert.equal(dupWide.egress[0].status, "fail");
  const dupNull = auditStorey(R, {
    profile: "icc",
    rooms,
    doors: [],
    entrances: [{ x: 1, y: 2 }],
    ways: [{ x: 8, y: 1.75, g: 0, kind: "stair", width: null }, { x: 8, y: 2.25, g: 0, kind: "stair", width: null }],
    required: 2,
  });
  assert.equal(dupNull.egress[0].unmeasuredStairs, 1);
  assert.equal(dupNull.egress[0].status, "fail");
});

test("exit rules 6 (3A & 3B): narrow door in 2.6 m glazed sidelight opening blocks Room B without blocking adjacent 1.0 m corridor; unfindable far jamb yields cannot tell", () => {
  // 3A: 0.70 m door at x = 3.45 in 2.6 m rough opening (3.0..5.6, 2.15 m to far jamb).
  const zW0 = 2.0, zW1 = 2.2;
  const walls3A = [
    box3(-0.2, 0, -0.2, 12.2, 3, 0), box3(-0.2, 0, zW1 + 4, 12.2, 3, zW1 + 4.2),
    box3(-0.2, 0, 0, 0, 3, zW1 + 4), box3(12, 0, 0, 12.2, 3, zW1 + 4),
    box3(0, 0, zW0, 3.0, 3, zW1), box3(5.6, 0, zW0, 9.05, 3, zW1), box3(9.95, 0, zW0, 12, 3, zW1),
    box3(7.5, 0, zW1, 7.7, 3, zW1 + 4),
  ];
  const floors = [box3(-0.5, -0.2, -0.5, 12.5, 0, zW1 + 4.5)];
  const rooms3A = [roomRect("Corridor", 0, 0, 12, zW0), roomRect("Room B", 0, zW1, 7.5, zW1 + 4), roomRect("Room A", 7.7, zW1, 12, zW1 + 4)];
  const R3A = storeyRaster({ floors, walls: walls3A }, { level: 0, seeds: [[0.5, 1.0], [11.5, 1.0], [4.0, zW1 + 2], [9.5, zW1 + 2]], rooms: rooms3A, cell: 0.05 });
  const out3A = auditStorey(R3A, {
    profile: "icc",
    rooms: rooms3A,
    doors: [{ x: 3.45, y: zW0 + 0.1, width: 0.7, label: "Door+Sidelight B" }, { x: 9.5, y: zW0 + 0.1, width: 0.9, label: "Door A" }],
    entrances: [{ x: 0.5, y: 1.0 }],
    ways: [{ x: 0.5, y: 1.0, kind: "exit" }],
    required: 1,
  });
  assert.equal(out3A.reached.chair.has(1), false, "3A: Room B behind 0.70 m door in 2.6 m sidelight opening must be blocked");
  assert.equal(out3A.issues.filter((i) => i.severity === "high").length, 1);

  // 3B: Legal 1.0 m corridor past 0.70 m side closet door in 2.6 m opening.
  const zC0 = 1.0, zC1 = 1.2;
  const walls3B = [
    box3(-0.2, 0, -0.2, 12.2, 3, 0), box3(-0.2, 0, zC1 + 4, 12.2, 3, zC1 + 4.2),
    box3(-0.2, 0, 0, 0, 3, zC1 + 4), box3(12, 0, 0, 12.2, 3, zC1 + 4),
    box3(0, 0, zC0, 3.6, 3, zC1), box3(6.2, 0, zC0, 9.05, 3, zC1), box3(9.95, 0, zC0, 12, 3, zC1),
    box3(7.5, 0, zC1, 7.7, 3, zC1 + 4),
  ];
  const rooms3B = [roomRect("Corridor", 0, 0, 12, zC0), roomRect("Closet", 0, zC1, 7.5, zC1 + 4), roomRect("Room A", 7.7, zC1, 12, zC1 + 4)];
  const R3B = storeyRaster({ floors: [box3(-0.5, -0.2, -0.5, 12.5, 0, zC1 + 4.5)], walls: walls3B }, { level: 0, seeds: [[0.5, 0.5], [11.5, 0.5], [4.0, zC1 + 2], [9.5, zC1 + 2]], rooms: rooms3B, cell: 0.05 });
  const out3B = auditStorey(R3B, {
    profile: "icc",
    rooms: rooms3B,
    doors: [{ x: 4.0, y: zC0 + 0.1, width: 0.7, label: "Closet Door" }, { x: 9.5, y: zC0 + 0.1, width: 0.9, label: "Door A" }],
    entrances: [{ x: 0.5, y: 0.5 }],
    ways: [{ x: 0.5, y: 0.5, kind: "exit" }],
    required: 1,
  });
  assert.equal(out3B.reached.chair.has(2), true, "3B: legal 1.0 m corridor to Room A must stay open");
  assert.equal(out3B.issues.filter((i) => i.name === "Room A").length, 0);

  // Unbounded storefront opening (> 4 m to far jamb) beside 1.0 m corridor: no 0.6 m disc, corridor open, door gives cannot tell.
  const wallsOpen = [
    box3(-0.2, 0, -0.2, 12.2, 3, 0), box3(-0.2, 0, zC1 + 4, 12.2, 3, zC1 + 4.2),
    box3(-0.2, 0, 0, 0, 3, zC1 + 4), box3(12, 0, 0, 12.2, 3, zC1 + 4),
    box3(0, 0, zC0, 2.0, 3, zC1), box3(9.0, 0, zC0, 9.05, 3, zC1), box3(9.95, 0, zC0, 12, 3, zC1),
    box3(8.8, 0, zC1, 9.0, 3, zC1 + 4),
  ];
  const roomsOpen = [roomRect("Corridor", 0, 0, 12, zC0), roomRect("Open Bay", 0, zC1, 8.8, zC1 + 4), roomRect("Room A", 9.0, zC1, 12, zC1 + 4)];
  const ROpen = storeyRaster({ floors: [box3(-0.5, -0.2, -0.5, 12.5, 0, zC1 + 4.5)], walls: wallsOpen }, { level: 0, seeds: [[0.5, 0.5], [11.5, 0.5], [4.0, zC1 + 2], [10.5, zC1 + 2]], rooms: roomsOpen, cell: 0.05 });
  const outOpen = auditStorey(ROpen, {
    profile: "icc",
    rooms: roomsOpen,
    doors: [{ x: 2.5, y: zC0 + 0.1, width: 0.7, label: "Wide Storefront Door" }, { x: 9.5, y: zC0 + 0.1, width: 0.9, label: "Door A" }],
    entrances: [{ x: 0.5, y: 0.5 }],
    ways: [{ x: 0.5, y: 0.5, kind: "exit" }],
    required: 1,
  });
  assert.equal(outOpen.reached.chair.has(2), true, "unfindable far jamb must not drop a 0.6 m disc across adjacent 1.0 m corridor");
  // WC-1: a declared (not estimated) narrow door below the limit stays a high-severity fail even if the far jamb is unfindable.
  assert.equal(outOpen.doors[0].status, "fail", "declared narrow door stays fail even when jamb is unsealed");
  assert.ok(outOpen.issues.some((i) => i.severity === "high" && i.kind === "Door too narrow"));
  // An estimated door whose frame is above the limit with an unfindable far jamb yields cannot tell and keeps corridor open.
  const outOpenEst = auditStorey(ROpen, {
    profile: "icc",
    rooms: roomsOpen,
    doors: [
      { x: 2.5, y: zC0 + 0.1, width: 0.775, frameWidth: 0.915, widthEstimated: true, label: "Estimated Storefront Door" },
      { x: 9.5, y: zC0 + 0.1, width: 0.9, label: "Door A" },
    ],
    entrances: [{ x: 0.5, y: 0.5 }],
    ways: [{ x: 0.5, y: 0.5, kind: "exit" }],
    required: 1,
  });
  assert.equal(outOpenEst.reached.chair.has(2), true);
  assert.equal(outOpenEst.doors[0].status, "cannot tell");
});

test("exit rules 7 (2A-i & 2A-ii): missing exit door records vs graph exits and double door without leafM yield cannot tell", () => {
  const nodes = [], kinds = [], edges = [];
  const g = makeWing(nodes, kinds, edges, { x0: 0, z0: 0, w: 10, d: 10, level: 0 });
  const graph = { nodes: Float32Array.from(nodes), edges: Uint32Array.from(edges), kinds: Uint8Array.from(kinds), upAxis: "y", agentHeight: 0.75, spacing: 1 };
  const rUnmatched = codeCheck(graph, { exits: [g.id(0, 0), g.id(9, 0), g.id(9, 9)], levels: [0], exitDoors: [{ widthM: 0.9 }] });
  assert.equal(rUnmatched.doors.status, "cannot tell");
  assert.equal(summarizeResults({ codeResult: rUnmatched }).codePass, false);
  const rDoubleNull = codeCheck(graph, { exits: [g.id(0, 0)], levels: [0], exitDoors: [{ leafM: null, widthM: 1.4, leaves: 2 }] });
  assert.equal(rDoubleNull.doors.status, "cannot tell");
  const rNanLeaf = codeCheck(graph, { exits: [g.id(0, 0)], levels: [0], exitDoors: [{ leafM: NaN, widthM: 0.9 }] });
  assert.equal(rNanLeaf.doors.status, "cannot tell");
});

test("exit rules 8 (1B & 5B) and 1A-ii: interior hall steps stay one part, unflagged landing below storey does not cut it off, and isolated wallFace exit keeps fail", () => {
  // 1B: sound 1000 m2 single-storey open hall with 2-step interior KIND_STAIR transition across middle.
  {
    const nodes = [], kinds = [], edges = [];
    const east = makeWing(nodes, kinds, edges, { x0: 0, z0: 0, w: 20, d: 25, level: 0 });
    const west = makeWing(nodes, kinds, edges, { x0: 22, z0: 0, w: 20, d: 25, level: 0 });
    for (let z = 0; z < 25; z += 1) {
      const st = nodes.length / 3;
      nodes.push(21, 0.9, z);
      kinds.push(KIND_STAIR);
      edges.push(east.id(19, z), st, st, west.id(0, z));
    }
    const graph = { nodes: Float32Array.from(nodes), edges: Uint32Array.from(edges), kinds: Uint8Array.from(kinds), upAxis: "y", agentHeight: 0.75, spacing: 1 };
    const r = codeCheck(graph, { exits: [east.id(0, 0), west.id(19, 24)], levels: [0], exitDoors: [{ widthM: 0.9 }, { widthM: 0.9 }] });
    assert.equal(r.storeys[0].checks.find((c) => c.id === "exits").status, "pass");
    assert.equal(r.storeys[0].checks.find((c) => c.id === "separation").status, "pass");
  }
  // 5B: sound 2-storey building with unflagged KIND_FLOOR landing 0.4 m below Storey 2.
  {
    const nodes = [], kinds = [], edges = [];
    const s0 = makeWing(nodes, kinds, edges, { x0: 0, z0: 0, w: 10, d: 10, level: 0 });
    const s1 = makeWing(nodes, kinds, edges, { x0: 0, z0: 0, w: 10, d: 10, level: 3.5 });
    const stLow = nodes.length / 3; nodes.push(1, 2.0 + 0.75, 0); kinds.push(KIND_STAIR);
    const topLanding = nodes.length / 3; nodes.push(1, 3.1 + 0.75, 0); kinds.push(KIND_FLOOR);
    const stTop = nodes.length / 3; nodes.push(1, 3.3 + 0.75, 0); kinds.push(KIND_STAIR);
    edges.push(s0.id(1, 0), stLow, stLow, topLanding, topLanding, stTop, stTop, s1.id(1, 0));
    const graph = { nodes: Float32Array.from(nodes), edges: Uint32Array.from(edges), kinds: Uint8Array.from(kinds), upAxis: "y", agentHeight: 0.75, spacing: 1 };
    const opts = { exits: [s0.id(0, 0)], levels: [0, 3.5], exitDoors: [{ widthM: 0.9 }] };
    const r = codeCheck(graph, opts);
    assert.equal(r.storeys[1].unreached, 0);
    assert.equal(summarizeResults({ codeResult: r }).codePass, true);
    const field = exitField(prepareEgress(graph, opts));
    assert.equal(field.dist[s1.id(5, 5)], 9);
  }
  // 1A-ii: 500 m2 floor with 0 exits + 1 isolated wallFace exit must fail (not weaken to cannot tell).
  {
    const nodes = [], kinds = [], edges = [], wallFace = [];
    makeWing(nodes, kinds, edges, { x0: 0, z0: 0, w: 20, d: 25, level: 0 });
    for (let i = 0; i < 500; i += 1) wallFace.push(0);
    const wf = nodes.length / 3; nodes.push(30, 0.75, 0); kinds.push(KIND_FLOOR); wallFace.push(1);
    const graph = { nodes: Float32Array.from(nodes), edges: Uint32Array.from(edges), kinds: Uint8Array.from(kinds), wallFace: Uint8Array.from(wallFace), upAxis: "y", agentHeight: 0.75, spacing: 1 };
    const r = codeCheck(graph, { exits: [wf], levels: [0] });
    assert.equal(r.storeys[0].checks.find((c) => c.id === "exits").status, "fail");
  }
});

test("exit rules 9..12 plus 6A and 10A: roomWorst skips stairs/preserves sweep, dischargePocket commonPaths, criticalDoors own+neighbour rooms, caller crowd groups, and annex pickAutoPoints", () => {
  // 6B: sound Lobby with open KIND_STAIR node at index 0 is not over limit.
  {
    const nodes = [3, 0.75, 2], kinds = [KIND_STAIR], landing = [0], edges = [];
    const id0 = (x, z) => 1 + z * 6 + x;
    for (let z = 0; z < 4; z += 1) {
      for (let x = 0; x < 6; x += 1) {
        nodes.push(x, 0.75, z); kinds.push(KIND_FLOOR); landing.push(0);
        if (x > 0) edges.push(id0(x - 1, z), id0(x, z));
        if (z > 0) edges.push(id0(x, z - 1), id0(x, z));
      }
    }
    const s1n = nodes.length / 3; nodes.push(3, 4.25, 2); kinds.push(KIND_FLOOR); landing.push(0);
    edges.push(id0(3, 2), 0, 0, s1n);
    const g = { nodes: Float32Array.from(nodes), edges: Uint32Array.from(edges), kinds: Uint8Array.from(kinds), landing: Uint8Array.from(landing), upAxis: "y", agentHeight: 0.75, spacing: 1 };
    const map = egressMap(g, { exits: [id0(0, 0)], levels: [0, 3.5], rooms: [roomRect("Lobby", -0.5, -0.5, 6.5, 4.5, 0)], limit: 60 });
    assert.equal(map.rooms[0].dist, 8);
    assert.equal(map.rooms[0].over, false);
    assert.equal(map.rooms[0].unreached, 0);
  }
  // 6A: room with 1 unreached pocket + 9 reached nodes stays Infinity/over AND keeps catchment + sweep rerouting.
  {
    const nodes = [], kinds = [], edges = [];
    const add = (x, z, k = KIND_FLOOR) => { const id = nodes.length / 3; nodes.push(x, 0.75, z); kinds.push(k); return id; };
    const e0 = add(0, 0, KIND_DOOR);
    let prev = e0;
    for (let x = 1; x <= 9; x += 1) { const id = add(x, 0); edges.push(prev, id); prev = id; }
    const e1 = add(10, 0, KIND_DOOR); edges.push(prev, e1);
    add(5, 2, KIND_FLOOR);
    const g = { nodes: Float32Array.from(nodes), edges: Uint32Array.from(edges), kinds: Uint8Array.from(kinds), upAxis: "y", agentHeight: 0.75, spacing: 1 };
    const map = egressMap(g, { exits: [e0, e1], levels: [0], rooms: [roomRect("Hall", 0.5, -1, 9.5, 3, 0)], limit: 60 });
    assert.equal(map.rooms[0].dist, Infinity);
    assert.equal(map.rooms[0].over, true);
    assert.equal(map.exits.reduce((a, e) => a + e.catchment.rooms, 0), 1);
    assert.ok(map.sweep.single.some((s) => s.roomsRerouted === 1));
  }
  // 7B: sound dischargePocket 20 m two-way corridor between Stair 1 & Stair 2 has 0 common path.
  {
    const nodes = [], kinds = [], edges = [];
    const add = (x, y, z, k = KIND_FLOOR) => { const id = nodes.length / 3; nodes.push(x, y, z); kinds.push(k); return id; };
    const gA0 = add(-10, 0.75, 0, KIND_DOOR), gA1 = add(-8, 0.75, 0); edges.push(gA0, gA1);
    const gB = [];
    for (let x = 0; x <= 20; x += 1) { gB.push(add(x, 0.75, 0)); if (x > 0) edges.push(gB[x - 1], gB[x]); }
    const s2 = [];
    for (let x = -8; x <= 20; x += 1) { s2.push(add(x, 4.25, 0)); if (x > -8) edges.push(s2[s2.length - 2], s2[s2.length - 1]); }
    const stA = add(-8, 2.5, 0, KIND_STAIR); edges.push(gA1, stA, stA, s2[0]);
    const st1 = add(0, 2.5, 0, KIND_STAIR); edges.push(gB[0], st1, st1, s2[8]);
    const st2 = add(20, 2.5, 0, KIND_STAIR); edges.push(gB[20], st2, st2, s2[28]);
    const g = { nodes: Float32Array.from(nodes), edges: Uint32Array.from(edges), kinds: Uint8Array.from(kinds), upAxis: "y", agentHeight: 0.75, spacing: 1 };
    const map = egressMap(g, { exits: [gA0], levels: [0, 3.5], rooms: [roomRect("Corridor B", -0.5, -1, 20.5, 1, 0)], limit: 60 });
    assert.equal(map.common[gB[10]], 0);
    assert.equal(map.deadEnds.corridors.length, 0);
  }
  // 8A-ii & 8A-iii: criticalDoors keeps door's own room and non-KIND_DOOR exit's neighbouring rooms.
  {
    const g2 = {
      nodes: Float32Array.from([0, 0.75, 0, 1.5, 0.75, 0, 2.0, 0.75, 0, 4.0, 0.75, 0, 6.0, 0.75, 0]),
      edges: Uint32Array.from([0, 1, 1, 2, 2, 3, 3, 4]),
      kinds: Uint8Array.from([KIND_FLOOR, KIND_FLOOR, KIND_DOOR, KIND_FLOOR, KIND_DOOR]),
      upAxis: "y", agentHeight: 0.75, spacing: 1,
    };
    const crit2 = criticalDoors(prepareEgress(g2, { exits: [2, 4], levels: [0], rooms: [roomRect("Interior", 1.8, -1, 2.5, 1), roomRect("Porch", 3.5, -1, 6.5, 1)] }));
    assert.ok(crit2.doors.some((d) => d.door === 2 && d.names.includes("Interior")));

    const g3 = {
      nodes: Float32Array.from([0, 0.75, 0, 2, 0.75, 0, 4, 0.75, 0, 6, 0.75, 0]),
      edges: Uint32Array.from([0, 1, 1, 2, 2, 3]),
      kinds: Uint8Array.from([KIND_FLOOR, KIND_FLOOR, KIND_FLOOR, KIND_DOOR]),
      upAxis: "y", agentHeight: 0.75, spacing: 1,
    };
    const crit3 = criticalDoors(prepareEgress(g3, { exits: [1, 3], levels: [0], rooms: [roomRect("Interior", -1, -1, 1, 1), roomRect("Porch", 1.5, -1, 6.5, 1)] }));
    assert.ok(crit3.doors.some((d) => d.door === 1 && d.names.includes("Interior")));
  }
  // 9B: explicit caller group on wallFace-only corridor keeps all 5 people.
  {
    const nodes = [], kinds = [], edges = [], wallFace = [];
    for (let i = 0; i < 10; i += 1) { nodes.push(i * 0.5, 0.75, 0); kinds.push(KIND_FLOOR); wallFace.push(1); if (i > 0) edges.push(i - 1, i); }
    const ex = nodes.length / 3; nodes.push(-0.5, 0.75, 0); kinds.push(KIND_DOOR); wallFace.push(0); edges.push(ex, 0);
    const g = { nodes: Float32Array.from(nodes), edges: Uint32Array.from(edges), kinds: Uint8Array.from(kinds), wallFace: Uint8Array.from(wallFace), spacing: 0.5, agentHeight: 0.75, upAxis: "y" };
    const out = simulateCrowd(g, { exits: [ex], groups: [{ nodes: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], count: 5 }], seed: 1 });
    assert.equal(out.people, 5);
    assert.equal(out.short, 0);
    assert.ok(out.lastOut > 0);
  }
  // 10A-i & 10A-ii: pickAutoPoints routes directly between known node indices without snap() hijack.
  {
    const nodes = [], kinds = [], edges = [];
    const main = makeWing(nodes, kinds, edges, { x0: 0, z0: 0, w: 60, d: 50, level: 0 });
    const annex = makeWing(nodes, kinds, edges, { x0: 80, z0: 0, w: 5, d: 5, level: 0 });
    const mainExit = main.id(59, 0);
    const annexExit = annex.id(4, 4);
    kinds[mainExit] = KIND_DOOR;
    kinds[annexExit] = KIND_DOOR;
    const g = { nodes: Float32Array.from(nodes), edges: Uint32Array.from(edges), kinds: Uint8Array.from(kinds), upAxis: "y" };
    const picked1 = pickAutoPoints(g, { final: [mainExit, annexExit] }, { existing: { start: [80, 0.75, 0] } });
    assert.deepEqual(picked1.exit, [84, 0.75, 4], "10A-i: annex start must route to annex exit");

    const n2 = [20, 0.75, 0, -50, 0.75, 0], k2 = [KIND_FLOOR, KIND_DOOR], e2 = [];
    for (let x = 10; x <= 20; x += 1) {
      const id = n2.length / 3; n2.push(x, 0.75, 0); k2.push(x === 20 ? KIND_DOOR : KIND_FLOOR);
      if (x > 10) e2.push(id - 1, id);
    }
    const g2 = { nodes: Float32Array.from(n2), edges: Uint32Array.from(e2), kinds: Uint8Array.from(k2), upAxis: "y" };
    const picked2 = pickAutoPoints(g2, { final: [1, 12] }, { existing: { start: [18, 0.75, 0] } });
    assert.deepEqual(picked2.exit, [20, 0.75, 0], "10A-ii: coincident isolated node must not hijack exit 12");
  }
});

// ============================================================================
// Exit-rule table tests, landings, steps and floor-area conservation, and
// regressions.
// ============================================================================
test("exit rules A&B table: judgeStoreyExits covers one part, two parts own/shared exits, chain of three, 556 on two exits, A.5 pockets, and B.1/B.2 separation", () => {
  const rectPts = (x0, z0, x1, z1) => [
    [x0, z0],
    [x1, z0],
    [x1, z1],
    [x0, z1],
  ];
  const cases = [
    {
      name: "one part: small ground shop with 1 exit passes, separation n/a",
      parts: [{ id: "A", area: 60, maxTravel: 12, exitIds: ["E1"], points: rectPts(0, 0, 10, 6) }],
      exits: { E1: [0, 0] },
      rank: 0,
      wantExits: "pass",
      wantSep: "n/a",
      wantFound: 1,
    },
    {
      name: "one part: voluntary second door on small ground shop never fails separation (B.1 / SEP-1)",
      parts: [{ id: "A", area: 60, maxTravel: 12, exitIds: ["E1", "E2"], points: rectPts(0, 0, 12, 5) }],
      exits: { E1: [0, 0], E2: [3, 0] },
      rank: 0,
      wantExits: "pass",
      wantSep: "n/a",
      wantFound: 2,
    },
    {
      name: "one part: 60 occupants on 1 exit fails",
      parts: [{ id: "A", occupants: 60, maxTravel: 18, exitIds: ["E1"], points: rectPts(0, 0, 20, 27) }],
      exits: { E1: [0, 0] },
      rank: 0,
      wantExits: "fail",
      wantSep: "n/a",
      wantFound: 1,
    },
    {
      name: "two parts, own exits: two small ground units with voluntary extra doors both pass with sep n/a",
      parts: [
        { id: "A", area: 63, maxTravel: 10, exitIds: ["E1", "E2"], points: rectPts(0, 0, 9, 7) },
        { id: "B", area: 63, maxTravel: 10, exitIds: ["E3", "E4"], points: rectPts(15, 0, 24, 7) },
      ],
      exits: { E1: [0, 0], E2: [2.5, 0], E3: [15, 0], E4: [17.5, 0] },
      rank: 0,
      wantExits: "pass",
      wantSep: "n/a",
      wantFound: 4,
    },
    {
      name: "two parts, own exits: two 60-occupant wings each with 1 own exit fail",
      parts: [
        { id: "A", occupants: 60, maxTravel: 18, exitIds: ["E1"], points: rectPts(0, 0, 20, 27) },
        { id: "B", occupants: 60, maxTravel: 18, exitIds: ["E2"], points: rectPts(30, 0, 50, 27) },
      ],
      exits: { E1: [0, 0], E2: [50, 27] },
      rank: 0,
      wantExits: "fail",
      wantSep: "n/a",
      wantFound: 2,
    },
    {
      name: "two parts, shared exit: two 27-occ suites on storey 2 (54 > 29) sharing 1 stair fail (A.4 / EX-1)",
      parts: [
        { id: "S", occupants: 27, maxTravel: 18, exitIds: ["ST1"], points: rectPts(0, 0, 20, 12) },
        { id: "N", occupants: 27, maxTravel: 18, exitIds: ["ST1"], points: rectPts(0, 12, 20, 24) },
      ],
      exits: { ST1: [10, 12] },
      rank: 1,
      wantExits: "fail",
      wantSep: "n/a",
      wantFound: 1,
    },
    {
      name: "two parts, shared exits: two 20x12 m suites sharing 2 central stairs 12 m apart fail whole-group diagonal 29.8 m (B.2 / SEP-2)",
      parts: [
        { id: "S", area: 240, maxTravel: 18, exitIds: ["ST1", "ST2"], points: rectPts(0, 0, 20, 12) },
        { id: "N", area: 240, maxTravel: 18, exitIds: ["ST1", "ST2"], points: rectPts(0, 12, 20, 24) },
      ],
      exits: { ST1: [4, 12], ST2: [16, 12] },
      rank: 1,
      wantExits: "pass",
      wantSep: "fail",
      wantFound: 2,
    },
    {
      name: "a chain of three: P1--E1--P2--E2--P3 totaling 60 occupants (> 49) fails because single-exit allowance is tested on the group",
      parts: [
        { id: "P1", occupants: 20, maxTravel: 10, exitIds: ["E1"], points: rectPts(0, 0, 10, 18) },
        { id: "P2", occupants: 20, maxTravel: 10, exitIds: ["E1", "E2"], points: rectPts(10, 0, 20, 18) },
        { id: "P3", occupants: 20, maxTravel: 10, exitIds: ["E2"], points: rectPts(20, 0, 30, 18) },
      ],
      exits: { E1: [10, 0], E2: [20, 18] },
      rank: 0,
      wantExits: "fail",
      wantSep: "pass",
      wantFound: 2,
    },
    {
      name: "a chain of three: P1--E1--P2--E2--P3 totaling 30 occupants (<= 49, short walk) qualifies as one single-exit group and passes (sep n/a)",
      parts: [
        { id: "P1", occupants: 10, maxTravel: 10, exitIds: ["E1"], points: rectPts(0, 0, 10, 9) },
        { id: "P2", occupants: 10, maxTravel: 10, exitIds: ["E1", "E2"], points: rectPts(10, 0, 20, 9) },
        { id: "P3", occupants: 10, maxTravel: 10, exitIds: ["E2"], points: rectPts(20, 0, 30, 9) },
      ],
      exits: { E1: [10, 0], E2: [20, 0] },
      rank: 0,
      wantExits: "pass",
      wantSep: "n/a",
      wantFound: 2,
    },
    {
      name: "a chain of three: 600 occupants across 3 parts with 2 exits each on 3 well-separated exits passes",
      parts: [
        { id: "P1", occupants: 200, maxTravel: 25, exitIds: ["E1", "E2"], points: rectPts(0, 0, 30, 60) },
        { id: "P2", occupants: 200, maxTravel: 25, exitIds: ["E2", "E3"], points: rectPts(30, 0, 60, 60) },
        { id: "P3", occupants: 200, maxTravel: 25, exitIds: ["E3", "E1"], points: rectPts(60, 0, 90, 60) },
      ],
      exits: { E1: [0, 0], E2: [45, 60], E3: [90, 0] },
      rank: 0,
      wantExits: "pass",
      wantSep: "pass",
      wantFound: 3,
    },
    {
      name: "556 people on two exits: two 278-occupant parts sharing the same 2 exits need 3 exits and fail (EX-1 B)",
      parts: [
        { id: "L", area: 2500, maxTravel: 45, exitIds: ["E1", "E2"], points: rectPts(0, 0, 50, 50) },
        { id: "R", area: 2500, maxTravel: 45, exitIds: ["E1", "E2"], points: rectPts(52, 0, 102, 50) },
      ],
      exits: { E1: [51, 0], E2: [51, 50] },
      rank: 0,
      sprinklered: true,
      wantExits: "fail",
      wantSep: "pass",
      wantFound: 2,
    },
    {
      name: "A.5: zero-exit pocket under 10 m2 on a storey with exits yields cannot tell and names it",
      parts: [
        { id: "Main", name: "Main Office", area: 120, maxTravel: 12, exitIds: ["E1"], points: rectPts(0, 0, 12, 10) },
        { id: "Closet", name: "Meter Closet", area: 4.5, maxTravel: 0, unreached: 18, exitIds: [], points: rectPts(20, 0, 22, 2.25) },
      ],
      exits: { E1: [0, 0] },
      rank: 0,
      wantExits: "cannot tell",
      wantSep: "n/a",
      wantFound: 1,
      wantTextIncludes: "Meter Closet",
    },
    {
      name: "A.5: zero-exit walled-off wing >= 10 m2 on a storey with other exits fails",
      parts: [
        { id: "Main", name: "Main Office", area: 120, maxTravel: 12, exitIds: ["E1"], points: rectPts(0, 0, 12, 10) },
        { id: "Wing", name: "Walled Wing", area: 36, maxTravel: 0, unreached: 36, exitIds: [], points: rectPts(20, 0, 26, 6) },
      ],
      exits: { E1: [0, 0] },
      rank: 0,
      wantExits: "fail",
      wantSep: "n/a",
      wantFound: 1,
      wantTextIncludes: "Walled Wing",
    },
    {
      name: "small room: a 4 m2 WC opening onto one of the hall's two stairs yields cannot tell and names it",
      parts: [
        { id: "Hall", name: "Hall", area: 600, maxTravel: 20, exitIds: ["ST1", "ST2"], points: rectPts(0, 0, 30, 20) },
        { id: "WC", name: "Landing WC", area: 4, maxTravel: 2, exitIds: ["ST1"], points: rectPts(31, 0, 33, 2) },
      ],
      exits: { ST1: [0, 0], ST2: [30, 20] },
      rank: 1,
      wantExits: "cannot tell",
      wantSep: "pass",
      wantFound: 2,
      wantTextIncludes: "Landing WC",
    },
    {
      name: "small room control: a 12 m2 room in the same place still fails",
      parts: [
        { id: "Hall", name: "Hall", area: 600, maxTravel: 20, exitIds: ["ST1", "ST2"], points: rectPts(0, 0, 30, 20) },
        { id: "Room", name: "Landing Room", area: 12, maxTravel: 4, exitIds: ["ST1"], points: rectPts(31, 0, 34, 4) },
      ],
      exits: { ST1: [0, 0], ST2: [30, 20] },
      rank: 1,
      wantExits: "fail",
      wantSep: "pass",
      wantFound: 2,
    },
    {
      name: "small room control: a WC does not hide a hall with one stair too few",
      parts: [
        { id: "Hall", name: "Hall", area: 600, maxTravel: 20, exitIds: ["ST1"], points: rectPts(0, 0, 30, 20) },
        { id: "WC", name: "Landing WC", area: 4, maxTravel: 2, exitIds: ["ST1"], points: rectPts(31, 0, 33, 2) },
      ],
      exits: { ST1: [0, 0] },
      rank: 1,
      wantExits: "fail",
      wantSep: "n/a",
      wantFound: 1,
    },
    {
      name: "small room control: a WC and a walled-off closet are both named, each with its own reason",
      parts: [
        { id: "Hall", name: "Hall", area: 600, maxTravel: 20, exitIds: ["ST1", "ST2"], points: rectPts(0, 0, 30, 20) },
        { id: "WC", name: "Landing WC", area: 4, maxTravel: 2, exitIds: ["ST1"], points: rectPts(31, 0, 33, 2) },
        { id: "Closet", name: "Meter Closet", area: 4.5, maxTravel: 0, unreached: 18, exitIds: [], points: rectPts(40, 0, 42, 2.25) },
      ],
      exits: { ST1: [0, 0], ST2: [30, 20] },
      rank: 1,
      wantExits: "cannot tell",
      wantSep: "pass",
      wantFound: 2,
      wantTextIncludes: "Meter Closet (under 10 m², reaches no exit on the graph); Landing WC (under 10 m², has one way out",
    },
  ];
  for (const tc of cases) {
    const out = judgeStoreyExits(tc.parts, { exits: tc.exits, rank: tc.rank, sprinklered: Boolean(tc.sprinklered) });
    assert.equal(out.exits, tc.wantFound, `${tc.name}: found exits`);
    assert.equal(out.exitsCheck.status, tc.wantExits, `${tc.name}: exits status (${out.exitsCheck.text})`);
    assert.equal(out.separationCheck.status, tc.wantSep, `${tc.name}: sep status (${out.separationCheck.text})`);
    if (tc.wantTextIncludes) {
      assert.ok(out.exitsCheck.text.includes(tc.wantTextIncludes), `${tc.name}: text should name ${tc.wantTextIncludes}, got: ${out.exitsCheck.text}`);
    }
  }
});

test("exit rules C: landings/steps rules (EX-2, EX-3, RD-2) and judged floor-area conservation (C.3)", () => {
  // C.2 (EX-2 A/B): 0.70 m interior steps inside one storey never split a part.
  {
    const nodes = [], kinds = [], edges = [];
    const main = makeWing(nodes, kinds, edges, { x0: 0, z0: 0, w: 56, d: 10, level: 0 });
    const stage = makeWing(nodes, kinds, edges, { x0: 57, z0: 0, w: 14, d: 4, level: 0.7 });
    const step = nodes.length / 3;
    nodes.push(56, 0.35 + 0.75, 2);
    kinds.push(KIND_STAIR);
    edges.push(main.id(55, 2), step, step, stage.id(0, 2));
    const g = { nodes: Float32Array.from(nodes), edges: Uint32Array.from(edges), kinds: Uint8Array.from(kinds), upAxis: "y", agentHeight: 0.75, spacing: 1 };
    const r = codeCheck(g, { exits: [main.id(0, 0), main.id(0, 9)], levels: [0, 4.0] });
    assert.equal(r.storeys[0].places, 560 + 56, "stage area must stay in storey 0");
    assert.equal(r.storeys[0].parts.length, 1, "0.70 m interior step keeps one part");
    assert.equal(r.storeys[0].checks.find((c) => c.id === "travel").status, "fail", "stage walk > 60 m fails travel");
  }
  // C.1 & C.3 (EX-3 A/B & RD-2): sunken foyer never merges two stairs, sunken dead-end room never disappears,
  // and judged area with outdoor ground differs ONLY by exterior cells.
  {
    const nodes = [], kinds = [], edges = [];
    const corr = makeWing(nodes, kinds, edges, { x0: 0, z0: 0, w: 51, d: 2, level: 0 });
    const sunk = makeWing(nodes, kinds, edges, { x0: 52, z0: 0, w: 15, d: 2, level: -0.25 });
    const stepDown = nodes.length / 3;
    nodes.push(51, -0.12 + 0.75, 0);
    kinds.push(KIND_STAIR);
    edges.push(corr.id(50, 0), stepDown, stepDown, sunk.id(0, 0));
    // Add an outdoor courtyard of 24 cells attached past the exit door.
    const porch = makeWing(nodes, kinds, edges, { x0: -7, z0: 0, w: 6, d: 4, level: 0 });
    edges.push(porch.id(5, 0), corr.id(0, 0));
    const exterior = new Uint8Array(nodes.length / 3);
    for (let z = 0; z < 4; z += 1) for (let x = 0; x < 6; x += 1) exterior[porch.id(x, z)] = 1;
    const gAll = { nodes: Float32Array.from(nodes), edges: Uint32Array.from(edges), kinds: Uint8Array.from(kinds), upAxis: "y", agentHeight: 0.75, spacing: 1 };
    const gExt = { ...gAll, exterior };
    const rAll = codeCheck(gAll, { exits: [corr.id(0, 0), corr.id(0, 1)], levels: [0] });
    const rExt = codeCheck(gExt, { exits: [corr.id(0, 0), corr.id(0, 1)], levels: [0] });
    assert.equal(rExt.storeys[0].area, 102 + 30, "sunken room preserved; outdoor porch excluded");
    assert.equal(rAll.storeys[0].area - rExt.storeys[0].area, 24, "C.3: judged area differs ONLY by outdoor ground");
    const partAreaSum = rExt.storeys[0].parts.reduce((a, p) => a + p.area, 0);
    assert.equal(partAreaSum, rExt.storeys[0].area, "C.3: sum of part areas equals storey judged area");
    assert.equal(rExt.storeys[0].checks.find((c) => c.id === "travel").status, "fail", "65+ m sunken room fails travel");
  }
});

test("exit rules D: WC-1 thick masonry wall, WC-3/RF-3 audit reasons, CR-1 partial wallFace fill, CD-3 outdoor porch, SEP-3 inner fire door, and DW-4 double door text", () => {
  // WC-1: 0.55 m masonry wall resolves jambs (throatFound === true) and blocks downstream rooms.
  {
    const walls = [
      box3(-0.2, 0, -0.2, 10.2, 3, 0), box3(-0.2, 0, 9.0, 10.2, 3, 9.2),
      box3(-0.2, 0, 0, 0, 3, 9.0), box3(10.0, 0, 0, 10.2, 3, 9.0),
      box3(0, 0, 2.0, 3.35, 3, 2.55), box3(4.65, 0, 2.0, 10.0, 3, 2.55),
    ];
    const floors = [box3(-0.5, -0.2, -0.5, 10.5, 0, 9.5)];
    const rooms = [roomRect("Corridor", 0, 0, 10, 2.0), roomRect("Anteroom B", 0, 2.55, 10, 9.0)];
    const R = storeyRaster({ floors, walls }, { level: 0, seeds: [[1, 1], [5, 5]], rooms, cell: 0.05 });
    const out = auditStorey(R, {
      profile: "icc",
      rooms,
      doors: [{ x: 3.7, y: 2.15, width: 0.7, label: "Masonry Door B" }],
      entrances: [{ x: 1, y: 1 }],
      ways: [{ x: 1, y: 1, kind: "exit" }],
      required: 1,
    });
    assert.equal(out.doors[0].throatFound, true, "WC-1: 0.55 m thick wall resolves throat");
    assert.equal(out.doors[0].status, "fail");
    assert.equal(out.reached.chair.has(1), false);
    assert.ok(out.issues.some((i) => i.severity === "high" && i.kind === "Door too narrow"));
  }
  // RF-3 & WC-3: auditStorey records exact cause for egress and rooms without hard-coding stair width.
  {
    const walls = [
      box3(-0.2, 0, -0.2, 12.2, 3, 0), box3(-0.2, 0, 6.0, 12.2, 3, 6.2),
      box3(-0.2, 0, 0, 0, 3, 6.0), box3(12.0, 0, 0, 12.2, 3, 6.0),
      box3(8.0, 0, 0, 8.2, 3, 2.5), box3(8.0, 0, 3.5, 8.2, 3, 6.0),
    ];
    const rooms = [roomRect("Main Hall", 0, 0, 8.0, 6.0), roomRect("East Lobby", 8.2, 0, 12.0, 6.0)];
    const R = storeyRaster({ floors: [box3(-0.5, -0.2, -0.5, 12.5, 0, 6.5)], walls }, { level: 0, seeds: [[2, 3], [10, 3]], rooms, cell: 0.05 });
    const a1 = auditStorey(R, {
      profile: "icc",
      rooms,
      doors: [{ x: 8.1, y: 3.0, width: 0.775, frameWidth: 0.915, widthEstimated: true, label: "Est Door" }],
      entrances: [{ x: 0.5, y: 3.0 }],
      ways: [{ x: 0.5, y: 3.0, g: 0, kind: "exit" }, { x: 11.5, y: 3.0, g: 1, kind: "exit" }],
      required: 2,
    });
    assert.equal(a1.egress[0].status, "cannot tell");
    assert.equal(a1.egress[0].reason, "door width estimated", "RF-3: zero-stair building records door width estimated");
    const a2 = auditStorey(R, {
      profile: "icc",
      rooms,
      doors: [{ x: 8.1, y: 3.0, width: 0.775, frameWidth: 0.915, widthEstimated: true, label: "Est Door" }],
      entrances: [{ x: 0.5, y: 3.0 }],
      ways: [{ x: 0.5, y: 3.0, g: 0, kind: "exit" }, { x: 11.5, y: 3.0, g: 1, kind: "stair", width: null }],
      required: 2,
    });
    assert.equal(a2.egress[0].reason, "door width estimated and stair width not measured");
  }
  // CR-1: caller group with 1 regular node + 11 wallFace nodes places all 10 people with short === 0.
  {
    const nodes = [], kinds = [], edges = [], wallFace = [];
    for (let i = 0; i < 12; i += 1) {
      nodes.push(i * 0.5, 0.75, 0);
      kinds.push(KIND_FLOOR);
      wallFace.push(i === 0 ? 0 : 1);
      if (i > 0) edges.push(i - 1, i);
    }
    const ex = nodes.length / 3;
    nodes.push(-0.5, 0.75, 0);
    kinds.push(KIND_DOOR);
    wallFace.push(0);
    edges.push(ex, 0);
    const g = { nodes: Float32Array.from(nodes), edges: Uint32Array.from(edges), kinds: Uint8Array.from(kinds), wallFace: Uint8Array.from(wallFace), spacing: 0.5, agentHeight: 0.75, upAxis: "y" };
    const out = simulateCrowd(g, { exits: [ex], groups: [{ nodes: Array.from({ length: 12 }, (_, i) => i), count: 10 }], seed: 1 });
    assert.equal(out.people, 10, "CR-1: fills shortfall from wallFace nodes");
    assert.equal(out.short, 0);
  }
  // CD-3: outdoor porch flagged exterior is not listed as a trapped room.
  {
    const g = {
      nodes: Float32Array.from([0, 0.75, 0, 2, 0.75, 0, 4, 0.75, 0]),
      edges: Uint32Array.from([0, 1, 1, 2]),
      kinds: Uint8Array.from([KIND_FLOOR, KIND_DOOR, KIND_FLOOR]),
      exterior: Uint8Array.from([0, 0, 1]),
      upAxis: "y",
      agentHeight: 0.75,
      spacing: 1,
    };
    const crit = criticalDoors(prepareEgress(g, { exits: [1], levels: [0], rooms: [roomRect("Living", -1, -1, 1, 1), roomRect("Porch", 3, -1, 5, 1)] }));
    assert.equal(crit.doors.some((d) => d.names.includes("Porch")), false, "CD-3: outdoor porch is not trapped");
  }
  // SEP-3: inner fire door with final exits beyond both sides merges hall and passes separation.
  {
    const nodes = [], kinds = [], edges = [];
    const west = makeWing(nodes, kinds, edges, { x0: 0, z0: 0, w: 5, d: 16, level: 0 });
    const east = makeWing(nodes, kinds, edges, { x0: 6, z0: 0, w: 24, d: 16, level: 0 });
    const dWest = nodes.length / 3; nodes.push(0, 0.75, -1); kinds.push(KIND_DOOR);
    const dMid = nodes.length / 3; nodes.push(5, 0.75, 0); kinds.push(KIND_DOOR);
    const dEast = nodes.length / 3; nodes.push(29, 0.75, 16); kinds.push(KIND_DOOR);
    edges.push(west.id(0, 0), dWest, west.id(4, 0), dMid, dMid, east.id(0, 0), east.id(23, 15), dEast);
    const g = { nodes: Float32Array.from(nodes), edges: Uint32Array.from(edges), kinds: Uint8Array.from(kinds), upAxis: "y", agentHeight: 0.75, spacing: 1 };
    const r = codeCheck(g, { exits: [dWest, dMid, dEast], levels: [0], exitDoors: [{ widthM: 0.9 }, { widthM: 0.9 }, { widthM: 0.9 }] });
    assert.equal(r.storeys[0].exits, 2, "SEP-3: inner fire door excluded from final exits");
    assert.equal(r.storeys[0].checks.find((c) => c.id === "separation").status, "pass");
  }
  // DW-4: double exit door with widthM: 1.6 and leafM: null reports missing single-leaf clear width.
  {
    const nodes = [], kinds = [], edges = [];
    const wing = makeWing(nodes, kinds, edges, { x0: 0, z0: 0, w: 6, d: 4, level: 0 });
    const g = { nodes: Float32Array.from(nodes), edges: Uint32Array.from(edges), kinds: Uint8Array.from(kinds), upAxis: "y", agentHeight: 0.75, spacing: 1 };
    const r = codeCheck(g, { exits: [wing.id(0, 0)], levels: [0], exitDoors: [{ widthM: 1.6, overallWidthM: 1.74, leaves: 2, leafM: null, operation: "DOUBLE_DOOR_SINGLE_SWING" }] });
    assert.equal(r.doors.status, "cannot tell");
    assert.ok(r.doors.text.includes("single-leaf clear width"), `DW-4: expected single-leaf clear width text, got: ${r.doors.text}`);
  }
});

// ============================================================================
// Three exit-rule corrections (K1, K2, K3) plus opposite controls.
// ============================================================================
test("exit rules K1..K3: neighbouring doors (K1), per-part separation (K2), outside stairs (K3), and opposite controls", () => {
  function makeBuilder() {
    const nodes = [], kinds = [], edges = [], ext = [];
    const add = (x, y, z, k, e = 0) => {
      nodes.push(x, y + 0.75, z);
      kinds.push(k);
      ext.push(e);
      return kinds.length - 1;
    };
    const wing = (w, d, y, x0 = 0, z0 = 0, e = 0) => {
      const b = kinds.length;
      const id = (x, z) => b + z * w + x;
      for (let z = 0; z < d; z += 1) {
        for (let x = 0; x < w; x += 1) {
          add(x0 + x, y, z0 + z, KIND_FLOOR, e);
          if (x) edges.push(id(x - 1, z), id(x, z));
          if (z) edges.push(id(x, z - 1), id(x, z));
        }
      }
      return id;
    };
    const door = (x, y, z, ...to) => {
      const v = add(x, y, z, KIND_DOOR);
      for (const t of to) edges.push(t, v);
      return v;
    };
    const stair = (x0, z0, x1, z1, ya, yb, a, b) => {
      let p = a;
      const k = 8;
      for (let i = 1; i < k; i += 1) {
        const v = add(x0 + ((x1 - x0) * i) / k, ya + ((yb - ya) * i) / k, z0 + ((z1 - z0) * i) / k, KIND_STAIR);
        edges.push(p, v);
        p = v;
      }
      edges.push(p, b);
    };
    const stair2 = (x0, z0, x1, z1, ya, yb, a, bs) => {
      stair(x0, z0, x1, z1, ya, yb, a, bs[0]);
      edges.push(kinds.length - 1, bs[1]);
    };
    const run = (exits, levels) => {
      const g = {
        nodes: Float32Array.from(nodes),
        edges: Uint32Array.from(edges),
        kinds: Uint8Array.from(kinds),
        exterior: Uint8Array.from(ext),
        openAir: Uint8Array.from(ext), // the yards here are open ground
        blocked: new Uint8Array(edges.length / 2),
        spacing: 1,
        upAxis: "y",
        agentHeight: 0.75,
      };
      return codeCheck(g, { exits, levels, exitDoors: exits.map(() => ({ widthM: 1, leafM: 1 })) });
    };
    return { wing, door, stair, stair2, run };
  }

  // K1: restaurant (960 m2) with 2 doors + walled-apart shop (48 m2) with front door 1.5 m from restaurant door.
  {
    const b = makeBuilder();
    const r = b.wing(40, 24, 0);
    const s = b.wing(6, 8, 0, 41, 0);
    const res = b.run([b.door(39.75, 0, -1, r(39, 0)), b.door(0, 0, 24, r(0, 23)), b.door(41.25, 0, -1, s(0, 0))], [0]);
    const st = res.storeys[0];
    assert.equal(st.exits, 3, "K1: walled-apart neighbouring doors stay separate exits");
    assert.equal(st.groups.length, 2, "K1: neighbouring doors do not merge walled-apart parts into one group");
    assert.equal(st.checks.find((c) => c.id === "exits").status, "pass");
    assert.equal(st.checks.find((c) => c.id === "separation").status, "pass");
  }
  // K1 opposite control: two doors of ONE room 1.5 m apart still merge and count once.
  {
    const b = makeBuilder();
    const r = b.wing(25, 24, 0); // 600 m2 -> 67 occ -> 2 exits needed
    const res = b.run([b.door(10, 0, -1, r(10, 0)), b.door(11.5, 0, -1, r(11, 0))], [0]);
    const st = res.storeys[0];
    assert.equal(st.exits, 1, "K1 control: two doors of the same room 1.5 m apart count once");
    assert.equal(st.checks.find((c) => c.id === "exits").status, "fail");
  }

  // K2: Storey 2 part P (900 m2) has two stairs close together; neighbour Q shares one and has a far stair -> fail naming P.
  {
    const b = makeBuilder();
    const g = b.wing(80, 30, 0);
    const p = b.wing(30, 30, 3.5);
    const q = b.wing(30, 30, 3.5, 40, 0);
    b.stair(26, 3, 26, 11, 0, 3.5, g(26, 3), p(26, 12));
    b.stair2(35, 3, 35, 11, 0, 3.5, g(35, 3), [p(29, 12), q(0, 12)]);
    b.stair(68, 20, 68, 28, 0, 3.5, g(68, 20), q(28, 29));
    const res = b.run([b.door(0, 0, -1, g(0, 0)), b.door(79, 0, 30, g(79, 29))], [0, 3.5]);
    const s2 = res.storeys[1];
    const sep = s2.checks.find((c) => c.id === "separation");
    assert.equal(s2.checks.find((c) => c.id === "exits").status, "pass");
    assert.equal(sep.status, "fail", "K2: part P's own close stairs must fail separation");
    assert.ok(sep.text.includes("part #1"), `K2: separation text must name failing part, got: ${sep.text}`);
  }
  // K2 opposite control: same part P with stairs far apart passes.
  {
    const b = makeBuilder();
    const g = b.wing(80, 30, 0);
    const p = b.wing(30, 30, 3.5);
    const q = b.wing(30, 30, 3.5, 40, 0);
    b.stair(1, 20, 1, 28, 0, 3.5, g(1, 20), p(1, 29));
    b.stair2(35, 3, 35, 11, 0, 3.5, g(35, 3), [p(29, 12), q(0, 12)]);
    b.stair(68, 20, 68, 28, 0, 3.5, g(68, 20), q(28, 29));
    const res = b.run([b.door(0, 0, -1, g(0, 0)), b.door(79, 0, 30, g(79, 29))], [0, 3.5]);
    const s2 = res.storeys[1];
    assert.equal(s2.checks.find((c) => c.id === "exits").status, "pass");
    assert.equal(s2.checks.find((c) => c.id === "separation").status, "pass", "K2 control: stairs far apart pass");
  }

  // K3: Storey 2 with one inside stair and one outside stair down to outdoor ground -> 2 exits, pass.
  {
    const b = makeBuilder();
    const a0 = b.wing(30, 24, 0);
    const a1 = b.wing(30, 24, 3.5);
    const y = b.wing(12, 24, 0, 34, 0, 1);
    b.stair(2, 2, 2, 10, 0, 3.5, a0(2, 1), a1(2, 11));
    b.stair(31, 20, 33, 12, 3.5, 0, a1(29, 20), y(0, 12));
    const g = b.door(30, 0, 2, a0(29, 2), y(0, 2));
    const w = b.door(-1, 0, 20, a0(0, 20));
    const res = b.run([g, w], [0, 3.5]);
    const s2 = res.storeys[1];
    assert.equal(s2.exits, 2, "K3: outside stair to outdoor ground counts as second exit on storey 2");
    assert.equal(s2.checks.find((c) => c.id === "exits").status, "pass");
    assert.equal(s2.checks.find((c) => c.id === "separation").status, "pass");
  }
  // K3 opposite control: steps inside one storey next to outdoor ground still do NOT count as a stair exit,
  // and outdoor ground still does not merge two walled-apart indoor wings.
  {
    const b = makeBuilder();
    const a0 = b.wing(25, 24, 0);        // 600 m2 -> 67 occ -> 2 exits needed
    const b0 = b.wing(25, 24, 0, 40, 0); // 600 m2 -> 67 occ -> 2 exits needed
    const y = b.wing(12, 24, 0, 26, 0, 1); // outdoor ground at same storey 0 between a0 and b0
    const dA = b.door(-1, 0, 12, a0(0, 12));
    const dB = b.door(65, 0, 12, b0(24, 12));
    // Steps inside storey 0 (0.0 m -> 0.35 m -> 0.0 m) from a0 onto outdoor ground y and from y onto b0:
    // pieceStoreys = {0} (size 1), so these stay interior steps (never an exit stair) and outdoor ground stays excluded.
    b.stair(24, 12, 26, 12, 0, 0.35, a0(24, 12), y(0, 12));
    b.stair(37, 12, 40, 12, 0.35, 0, y(11, 12), b0(0, 12));
    const res = b.run([dA, dB], [0]);
    const s1 = res.storeys[0];
    assert.equal(s1.parts.length, 2, "K3 control: outdoor ground next to same-storey steps never merges indoor wings");
    assert.equal(s1.exits, 2, "K3 control: same-storey steps next to outdoor ground do not count as an extra stair exit");
    assert.equal(s1.checks.find((c) => c.id === "exits").status, "fail");
  }
});
