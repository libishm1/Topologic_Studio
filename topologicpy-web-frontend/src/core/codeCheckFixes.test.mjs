/** Regression tests for code-check and egress false-pass bugs K1 through K9. */
import test from "node:test";
import assert from "node:assert/strict";
import { codeCheck } from "./codeCheck.js";
import { commonPaths, exitField, prepareEgress } from "./egressMap.js";
import { CORE_ESCALATOR, coreItems } from "./cores.js";
import { KIND_STAIR, buildLatticeGraph, floorLevels } from "./lattice.js";
import { performanceCheck } from "./performanceCheck.js";
import { summarizeResults } from "./workflowMode.js";

/** Horizontal rectangle at height z (z up). */
function rectZ(x0, y0, x1, y1, z, itemId) {
  const pts = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]].flatMap(([x, y]) => [x, y, z]);
  return { positions: Float32Array.from(pts), indices: Uint32Array.from([0, 1, 2, 0, 2, 3]), itemId };
}

/** Closed box (z up). */
function boxZ(x0, y0, z0, x1, y1, z1, itemId) {
  const corners = [];
  for (const z of [z0, z1]) {
    for (const [x, y] of [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]) corners.push(x, y, z);
  }
  const f = [[0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6], [0, 4, 5], [0, 5, 1], [1, 5, 6], [1, 6, 2], [2, 6, 7], [2, 7, 3], [3, 7, 4], [3, 4, 0]];
  return { positions: Float32Array.from(corners), indices: Uint32Array.from(f.flat()), itemId };
}

test("K1: unreached pocket on discharge storey does not treat an up-only dead-end stair as an exit", () => {
  // Ground part A (x = 0..4) holds the only exit door at x = 0.
  // Ground part B (x = 10..14) is cut off from part A and connects only via a
  // stair going up to Storey 2 (x = 10..14), which has no exit or second stair.
  const nodes = [], kinds = [], edges = [];
  for (let x = 0; x < 5; x += 1) {
    nodes.push(x, 0.75, 0);
    kinds.push(0);
    if (x > 0) edges.push(x - 1, x);
  }
  for (let x = 0; x < 5; x += 1) {
    const id = 5 + x;
    nodes.push(10 + x, 0.75, 0);
    kinds.push(0);
    if (x > 0) edges.push(id - 1, id);
  }
  for (let x = 0; x < 5; x += 1) {
    const id = 10 + x;
    nodes.push(10 + x, 4.25, 0);
    kinds.push(0);
    if (x > 0) edges.push(id - 1, id);
  }
  // Stair node 15 joining Ground part B (node 9) to Storey 2 (node 14).
  nodes.push(14, 2.5, 0);
  kinds.push(1);
  edges.push(9, 15, 15, 14);

  const graph = {
    nodes: Float32Array.from(nodes),
    edges: Uint32Array.from(edges),
    kinds: Uint8Array.from(kinds),
    upAxis: "y",
    agentHeight: 0.75,
    spacing: 1,
  };
  const r = codeCheck(graph, { exits: [0], levels: [0, 3.5] });
  const ground = r.storeys[0];
  assert.equal(ground.unreached, 5, "disconnected pocket must stay unreached");
  assert.equal(ground.checks.find((c) => c.id === "unreached")?.status, "cannot tell");
  assert.equal(ground.exits, 1, "dead-end stair must not be counted as a second exit on ground");

  const base = prepareEgress(graph, { exits: [0], levels: [0, 3.5] });
  const field = exitField(base);
  assert.equal(field.dist[5], Infinity, "egressMap must also leave the cut-off pocket unreached");
});

test("K2: one stacked multi-storey staircase with landings > 2 m apart counts as 1 exit on the intermediate storey", () => {
  // 3 storeys (0, 3.5, 7 m), each 30 x 10 m (300 m2, 34 occupants, > 29 so
  // storey 2 needs 2 exits). One straight stacked staircase at x = 2..8, z = 0:
  // Flight A (0 -> 3.5 m) enters Storey 2 at x = 8; Flight B (3.5 -> 7 m)
  // leaves Storey 2 at x = 2 (6 m apart, > MERGE_M = 2 m).
  const W = 30, D = 10;
  const nodes = [], kinds = [], edges = [];
  const floorId = (s, x, z) => s * W * D + z * W + x;
  for (let s = 0; s < 3; s += 1) {
    const y = s * 3.5 + 0.75;
    for (let z = 0; z < D; z += 1) {
      for (let x = 0; x < W; x += 1) {
        const id = floorId(s, x, z);
        nodes.push(x, y, z);
        kinds.push(0);
        if (x > 0) edges.push(id - 1, id);
        if (z > 0) edges.push(id - W, id);
      }
    }
  }
  // Flight A: 5 stair nodes from (2, 0) on Storey 1 to (8, 0) on Storey 2.
  let prev = floorId(0, 2, 0);
  for (let i = 1; i <= 5; i += 1) {
    const v = nodes.length / 3;
    nodes.push(2 + i, 0.75 + (3.5 * i) / 6, 0);
    kinds.push(1);
    edges.push(prev, v);
    prev = v;
  }
  edges.push(prev, floorId(1, 8, 0));

  // Flight B: 5 stair nodes directly stacked above Flight A, from (2, 0) on Storey 2 to (8, 0) on Storey 3.
  prev = floorId(1, 2, 0);
  for (let i = 1; i <= 5; i += 1) {
    const v = nodes.length / 3;
    nodes.push(2 + i, 4.25 + (3.5 * i) / 6, 0);
    kinds.push(1);
    edges.push(prev, v);
    prev = v;
  }
  edges.push(prev, floorId(2, 8, 0));

  const graph = {
    nodes: Float32Array.from(nodes),
    edges: Uint32Array.from(edges),
    kinds: Uint8Array.from(kinds),
    upAxis: "y",
    agentHeight: 0.75,
    spacing: 1,
  };
  const r = codeCheck(graph, { exits: [floorId(0, 0, 0)], levels: [0, 3.5, 7] });
  const mid = r.storeys[1];
  assert.equal(mid.exits, 1, "stacked flights of one staircase must count as 1 exit, not 2");
  assert.equal(mid.checks.find((c) => c.id === "exits").status, "fail");
});

test("K3: second basement (rank -2) never receives single-exit allowance while first basement (rank -1) does", () => {
  // Levels -7 m (B2), -3.5 m (B1), 0 m (Ground): 10 x 10 m each (100 m2, 12 occupants),
  // one stair chain at (0, 0), exit door on Ground at (0, 0).
  const W = 10, D = 10;
  const levels = [-7, -3.5, 0];
  const nodes = [], kinds = [], edges = [];
  const floorId = (s, x, z) => s * W * D + z * W + x;
  for (let s = 0; s < levels.length; s += 1) {
    const y = levels[s] + 0.75;
    for (let z = 0; z < D; z += 1) {
      for (let x = 0; x < W; x += 1) {
        const id = floorId(s, x, z);
        nodes.push(x, y, z);
        kinds.push(0);
        if (x > 0) edges.push(id - 1, id);
        if (z > 0) edges.push(id - W, id);
      }
    }
  }
  for (let s = 0; s < 2; s += 1) {
    const v = nodes.length / 3;
    nodes.push(0, (levels[s] + levels[s + 1]) / 2 + 0.75, 0);
    kinds.push(1);
    edges.push(floorId(s, 0, 0), v, v, floorId(s + 1, 0, 0));
  }
  const graph = {
    nodes: Float32Array.from(nodes),
    edges: Uint32Array.from(edges),
    kinds: Uint8Array.from(kinds),
    upAxis: "y",
    agentHeight: 0.75,
    spacing: 1,
  };
  const r = codeCheck(graph, { exits: [floorId(2, 0, 0)], levels });
  assert.equal(r.storeys[2].checks.find((c) => c.id === "exits").status, "pass", "ground allows 1 exit");
  assert.equal(r.storeys[1].checks.find((c) => c.id === "exits").status, "pass", "first basement allows 1 exit");
  assert.equal(r.storeys[0].checks.find((c) => c.id === "exits").status, "fail", "second basement requires 2 exits");
});

test("K4: escalator with useLifts enabled stays walkable but is not tagged KIND_STAIR or counted as a fire exit", () => {
  // Two-storey 10 x 10 m building with an escalator core and no modelled stair.
  const floors = [rectZ(0, 0, 10, 10, 0), rectZ(0, 3, 10, 10, 3), rectZ(0, 0, 6, 3, 3)];
  const tallWall = boxZ(-0.2, 0, 0, 0, 10, 5.8);
  const coreMeshes = [boxZ(6, 0, 0, 10, 3, 5.8, 201)];
  const cores = coreItems([{ itemId: 201, type: "IFCTRANSPORTELEMENT", name: "ESC-1", predefined: "ESCALATOR" }]);
  assert.equal(cores[0].kind, CORE_ESCALATOR);

  const built = buildLatticeGraph({
    floors,
    walls: [tallWall],
    cores,
    coreMeshes,
    useLifts: true,
    upAxis: "z",
    spacing: 0.5,
    agentHeight: 0,
  });
  assert.equal(built.cores[0].linked, 1, "escalator still connects the two levels when useLifts is true");
  assert.equal(built.stats.stairNodes, 0, "escalator nodes must not be tagged KIND_STAIR");
  assert.equal(Array.from(built.kinds).filter((k) => k === KIND_STAIR).length, 0);

  const graph = {
    nodes: built.points,
    edges: built.edges,
    kinds: built.kinds,
    wallFace: built.wallFace,
    blocked: built.blocked,
    upAxis: "z",
    agentHeight: 0,
    spacing: built.spacing,
  };
  // Pick a ground-floor node as the exit door.
  let exitNode = -1;
  for (let v = 0; v < built.stats.nodes; v += 1) {
    if (built.kinds[v] === 0 && Math.abs(built.points[v * 3 + 2]) < 0.1) {
      exitNode = v;
      break;
    }
  }
  const r = codeCheck(graph, { exits: [exitNode], levels: [0, 3] });
  assert.equal(r.storeys[1].exits, 0, "escalator must not count as an exit stair on upper storey");
  assert.equal(r.storeys[1].checks.find((c) => c.id === "exits").status, "fail");
});

test("K5: upper-storey open-air fire exit door keeps upper stairs as exits instead of marking the upper storey discharge", () => {
  // 2-storey 41 m corridor (levels 0, 3.5 m). Ground exit door at x = 0,
  // stair at x = 40, plus an upper-storey open-air FireExit door at x = 0.
  const L = 41;
  const nodes = [], kinds = [], edges = [];
  const id = (s, x) => s * L + x;
  for (let s = 0; s < 2; s += 1) {
    for (let x = 0; x < L; x += 1) {
      nodes.push(x, s * 3.5 + 0.75, 0);
      kinds.push(0);
      if (x > 0) edges.push(id(s, x - 1), id(s, x));
    }
  }
  const stair = nodes.length / 3;
  nodes.push(L - 1, 2.5, 0);
  kinds.push(1);
  edges.push(id(0, L - 1), stair, stair, id(1, L - 1));

  const graph = {
    nodes: Float32Array.from(nodes),
    edges: Uint32Array.from(edges),
    kinds: Uint8Array.from(kinds),
    upAxis: "y",
    agentHeight: 0.75,
    spacing: 1,
  };
  const r = codeCheck(graph, { exits: [id(0, 0), id(1, 0)], levels: [0, 3.5] });
  assert.equal(r.storeys[0].discharge, true);
  assert.equal(r.storeys[1].discharge, false, "upper storey with fire escape door is not street-level discharge");
  assert.equal(r.storeys[1].exits, 2, "upper storey must count both the fire exit door and the stair");
  assert.equal(r.storeys[1].maxTravel, 20, "max travel on upper storey should be 20 m, not 40 m");
});

test("K6: wall-face (hugWalls) nodes carry zero area weight in codeCheck and performanceCheck", () => {
  // 30 x 2 m walled corridor built with hugWalls true vs false.
  const floors = [rectZ(0, 0, 30, 2, 0)];
  const walls = [
    boxZ(-0.2, -0.2, 0, 30.2, 0.1, 3),
    boxZ(-0.2, 1.9, 0, 30.2, 2.2, 3),
    boxZ(-0.2, 0, 0, 0.1, 2, 3),
    boxZ(29.9, 0, 0, 30.2, 2, 3),
  ];
  const common = { floors, walls, upAxis: "z", spacing: 0.5, agentHeight: 0 };
  const plain = buildLatticeGraph({ ...common, hugWalls: false });
  const hugged = buildLatticeGraph({ ...common, hugWalls: true });
  assert.ok(hugged.stats.wallFaceNodes > 50, `expected wall-face nodes, got ${hugged.stats.wallFaceNodes}`);

  const toGraph = (b) => ({
    nodes: b.points,
    edges: b.edges,
    kinds: b.kinds,
    wallFace: b.wallFace,
    blocked: b.blocked,
    upAxis: "z",
    agentHeight: 0,
    spacing: b.spacing,
  });
  const gPlain = toGraph(plain);
  const gHug = toGraph(hugged);
  const ccPlain = codeCheck(gPlain, { exits: [0], levels: [0] });
  const ccHug = codeCheck(gHug, { exits: [0], levels: [0] });
  assert.ok(ccHug.storeys[0].area <= 60, `corridor area ${ccHug.storeys[0].area} m2 must not exceed 60 m2`);
  assert.equal(ccHug.storeys[0].area, ccPlain.storeys[0].area, "hugWalls must not inflate storey area");
  assert.equal(ccHug.storeys[0].occupants, ccPlain.storeys[0].occupants, "hugWalls must not inflate occupant load");

  const opts = {
    levels: [0],
    exits: [0],
    horizon: 600,
    step: 1,
    detection: 30,
    alarm: 0,
    pre1: 30,
    pre99: 120,
    queues: { occupantArea: 9, cellArea: 0.25 },
  };
  const pPlain = performanceCheck(gPlain, new Float64Array(plain.stats.nodes).fill(500), opts);
  const pHug = performanceCheck(gHug, new Float64Array(hugged.stats.nodes).fill(500), opts);
  assert.ok(
    Math.abs(pHug.queues.occupants - pPlain.queues.occupants) < 1e-6,
    `performanceCheck queue occupants ${pHug.queues.occupants} must match plain ${pPlain.queues.occupants}`,
  );
});

test("K7: summarizeResults rolls up cannot-tell, door widths, and names actual failing check kinds", () => {
  const unreached = summarizeResults({
    codeResult: {
      limit: 60,
      storeys: [
        {
          checks: [
            { id: "travel", status: "pass" },
            { id: "unreached", status: "cannot tell" },
            { id: "exits", status: "pass" },
          ],
        },
      ],
      doors: { status: "pass" },
    },
  });
  assert.equal(unreached.codePass, false, "unreached floor must not report Pass");
  assert.match(unreached.codeSummary, /cannot tell/i);
  assert.match(unreached.codeSummary, /unreached/i);

  const narrowDoor = summarizeResults({
    codeResult: {
      limit: 60,
      storeys: [{ checks: [{ id: "travel", status: "pass" }, { id: "exits", status: "pass" }] }],
      doors: { status: "fail" },
    },
  });
  assert.equal(narrowDoor.codePass, false, "narrow exit door failure must not report Pass");
  assert.match(narrowDoor.codeSummary, /door/i);

  const tooFewExits = summarizeResults({
    codeResult: {
      limit: 60,
      storeys: [{ checks: [{ id: "travel", status: "pass" }, { id: "exits", status: "fail" }] }],
      doors: { status: "pass" },
    },
  });
  assert.equal(tooFewExits.codePass, false);
  assert.match(tooFewExits.codeSummary, /exit/i);
  assert.doesNotMatch(tooFewExits.codeSummary, /over limit/i);
});

test("K8: commonPaths on a ground corridor with 1 exit door and 1 stair up does not pair the stair as a second exit", () => {
  // 10 m ground corridor (x = 0..10), 1 exit door at x = 0, stair at x = 10
  // rising to upper storey (x = 10..15).
  const nodes = [], kinds = [], edges = [];
  for (let x = 0; x <= 10; x += 1) {
    nodes.push(x, 0.75, 0);
    kinds.push(0);
    if (x > 0) edges.push(x - 1, x);
  }
  const stair = nodes.length / 3; // 11
  nodes.push(10, 2.25, 0);
  kinds.push(1);
  for (let x = 10; x <= 15; x += 1) {
    const id = nodes.length / 3;
    nodes.push(x, 3.75, 0);
    kinds.push(0);
    if (x > 10) edges.push(id - 1, id);
  }
  edges.push(10, stair, stair, 12);

  const graph = {
    nodes: Float32Array.from(nodes),
    edges: Uint32Array.from(edges),
    kinds: Uint8Array.from(kinds),
    upAxis: "y",
    agentHeight: 0.75,
    spacing: 1,
  };
  const base = prepareEgress(graph, { exits: [0], levels: [0, 3] });
  const cp = commonPaths(base);
  assert.ok(Math.abs(cp[10] - 10) < 1e-6, `far end of 10 m one-exit ground corridor should have 10 m common path, got ${cp[10]}`);
  assert.ok(Math.abs(cp[5] - 5) < 1e-6, `midpoint should have 5 m common path, got ${cp[5]}`);
});

test("K9: stair landings >= 4 m2 do not create a phantom storey or shift upper-storey rank", () => {
  // Two 10 x 6 m storeys (60 m2, 7 occupants each) at 0 m and 3.5 m with a
  // 2.5 x 2.0 m (5 m2) mid-flight stair landing at 1.75 m.
  const ground = rectZ(0, 0, 10, 6, 0, 1);
  const upper35 = rectZ(0, 0, 10, 6, 3.5, 2);
  const upper30 = rectZ(0, 0, 10, 6, 3.0, 3);
  const taggedLanding35 = { ...rectZ(7.5, 2, 10, 4, 1.75, 4), landing: true };
  const taggedLanding30 = { ...rectZ(7.5, 2, 10, 4, 1.5, 5), landing: true };
  const untaggedLanding = rectZ(7.5, 2, 10, 4, 1.75, 6);
  // Two stair flights reaching the 1.75 m landing from 0 m and rising to 3.5 m.
  const stairMeshes = [];
  for (let i = 0; i < 10; i += 1) {
    stairMeshes.push(rectZ(4.5 + i * 0.3, 2, 4.8 + i * 0.3, 3, (i + 1) * 0.175, 10));
    stairMeshes.push(rectZ(7.2 - i * 0.3, 3, 7.5 - i * 0.3, 4, 1.75 + (i + 1) * 0.175, 10));
  }

  const round2 = (xs) => xs.map((x) => Math.round(x * 100) / 100);
  assert.deepEqual(
    round2(floorLevels([ground, upper35, taggedLanding35], "z")),
    [0, 3.5],
    "tagged IfcSlab LANDING >= 4 m2 must not create a phantom storey",
  );
  assert.deepEqual(
    round2(floorLevels([ground, upper30, taggedLanding30], "z")),
    [0, 3],
    "tagged landing at 1.5 m between 0 m and 3 m must not chain two storeys into one",
  );
  assert.deepEqual(
    round2(floorLevels([ground, upper35, untaggedLanding], "z", { stairs: stairMeshes })),
    [0, 3.5],
    "untagged mid-flight landing touching stair core must not create a phantom storey",
  );
  assert.deepEqual(
    round2(floorLevels([ground, upper35, untaggedLanding], "z", { storeyElevations: [0, 3.5] })),
    [0, 3.5],
    "untagged landing not matching declared IfcBuildingStorey elevations must be dropped",
  );

  // End-to-end two-storey code check: 10 x 6 m storeys at 0 m and 3.5 m,
  // 1 exit door at ground, 1 dog-leg stair with a 5 m2 landing at 1.75 m.
  // A wall rising to 6.5 m keeps the 3.5 m floor slab from being treated as a roof.
  // Upper storey has <= 29 occupants and travel <= 22.86 m, so rank 1 passes
  // with 1 exit; on 49fd791 the landing became Storey 2 and shifted the upper
  // floor to rank 2 (exits: fail).
  const built = buildLatticeGraph({
    floors: [ground, upper35, taggedLanding35],
    walls: [boxZ(-0.2, 0, 0, 0, 6, 6.5, 20)],
    stairs: stairMeshes,
    upAxis: "z",
    spacing: 0.5,
    agentHeight: 0,
  });
  const graph = {
    nodes: built.points,
    edges: built.edges,
    kinds: built.kinds,
    wallFace: built.wallFace,
    landing: built.landing,
    blocked: built.blocked,
    upAxis: "z",
    agentHeight: 0,
    spacing: built.spacing,
  };
  let exitNode = -1;
  for (let v = 0; v < built.stats.nodes; v += 1) {
    if (built.kinds[v] === 0 && !built.landing?.[v] && Math.abs(built.points[v * 3 + 2]) < 0.1) {
      exitNode = v;
      break;
    }
  }
  const levels = floorLevels([ground, upper35, taggedLanding35], "z", { stairs: stairMeshes });
  const r = codeCheck(graph, { exits: [exitNode], levels });
  assert.equal(r.storeys.length, 2, "two-storey building with 5 m2 landing must report exactly 2 storeys");
  assert.equal(r.storeys[1].exits, 1, "upper storey must see 1 stair exit through the landing");
  assert.equal(
    r.storeys[1].checks.find((c) => c.id === "exits").status,
    "pass",
    "qualifying second storey must pass single-exit rule instead of shifting to rank 2",
  );

  // Even when a caller passes an extra empty level [0, 1.75, 3.5], codeCheck
  // ranks non-empty storeys only so the upper storey stays rank 1.
  const rExtra = codeCheck(graph, { exits: [exitNode], levels: [0, 1.75, 3.5] });
  assert.equal(rExtra.storeys.length, 2);
  assert.equal(rExtra.storeys[1].checks.find((c) => c.id === "exits").status, "pass");
});
