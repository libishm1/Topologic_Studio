import test from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { FREE_SPEED, SFPE, STAIR_UP, simulateCrowd } from "./crowd.js";
import {
  EDGE_KIND,
  NAV_DEFAULTS,
  VERTEX_KIND,
  createGraphTopology,
  createHazardField,
  edgeSpeed,
  elementCapacity,
  finalizeNavCrowd,
  initNavCrowd,
  runNavCrowd,
  simulateGraphCrowd,
  stepNavCrowd,
  topologyFromGraph,
} from "./graphCrowd.js";
import { KIND_DOOR, KIND_FLOOR } from "./lattice.js";
import { DOSE_ISO, DOSE_PURSER, asphyxiantRate, heatRate } from "./tenability.js";

const here = path.dirname(fileURLToPath(import.meta.url));
const percentilesPath = path.resolve(here, "..", "..", "..", "tools", "validation", "rimea-test16-percentiles.json");
const RIMEA16_ROWS = JSON.parse(readFileSync(percentilesPath, "utf8")).rows;

// ------------------------------------------------------------------ helpers

function digestCrowd(out) {
  const h = createHash("sha256");
  for (const k of ["points", "segments", "first", "count", "outAt", "exitOf", "startAt", "goneAt"]) {
    h.update(k);
    h.update(Buffer.from(out[k].buffer, out[k].byteOffset, out[k].byteLength));
  }
  const scalars = { people: out.people, inside: out.inside, lastOut: out.lastOut, longestWait: out.longestWait, cutOff: out.cutOff, slowed: out.slowed, exits: out.exits };
  h.update(JSON.stringify(scalars));
  return h.digest("hex").toUpperCase();
}

function latticeRoom(nx, nz, exits = ["left"]) {
  const s = 0.5, h = 0.75;
  const nodes = [], kinds = [], edges = [];
  const id = (i, k) => i * nz + k;
  for (let i = 0; i < nx; i += 1) {
    for (let k = 0; k < nz; k += 1) {
      nodes.push(i * s, h, k * s);
      kinds.push(KIND_FLOOR);
    }
  }
  for (let i = 0; i < nx; i += 1) {
    for (let k = 0; k < nz; k += 1) {
      for (const [di, dk] of [[1, 0], [0, 1], [1, 1], [1, -1]]) {
        const a = i + di, b = k + dk;
        if (a < nx && b >= 0 && b < nz) edges.push(id(i, k), id(a, b));
      }
    }
  }
  const exitNodes = [], mid = Math.floor(nz / 2);
  for (const side of exits) {
    const v = nodes.length / 3;
    nodes.push(side === "left" ? -s : nx * s, h, mid * s);
    kinds.push(KIND_DOOR);
    edges.push(v, id(side === "left" ? 0 : nx - 1, mid));
    exitNodes.push(v);
  }
  return {
    graph: { nodes: Float32Array.from(nodes), edges: Int32Array.from(edges), kinds: Uint8Array.from(kinds), spacing: s, agentHeight: h, upAxis: "y" },
    exits: exitNodes,
  };
}

function chainCorridor({ totalLength, segments, width, angleRad = 0, doorWidth = width, kind = "corridor", binLength = 1.0 }) {
  const c = Math.cos(angleRad), s = Math.sin(angleRad);
  const segL = totalLength / segments;
  const vertices = [];
  const edges = [];
  for (let k = 0; k <= segments; k += 1) {
    const d = k * segL;
    vertices.push({
      x: d * c,
      y: 0,
      z: d * s,
      kind: k === segments ? "exit" : "junction",
      isExit: k === segments,
      doorWidth: k === segments ? doorWidth : 0,
    });
    if (k > 0) edges.push({ src: k - 1, dst: k, length: segL, width, kind });
  }
  return createGraphTopology({ vertices, edges, binLength });
}

function steadyFlow(outAt, loFrac = 0.15, hiFrac = 0.85) {
  const ts = Array.from(outAt).filter(Number.isFinite).sort((a, b) => a - b);
  const k0 = Math.max(1, Math.floor(ts.length * loFrac));
  const k1 = Math.min(ts.length - 1, Math.floor(ts.length * hiFrac));
  return (k1 - k0) / (ts[k1] - ts[k0]);
}

function agentPosAt(out, i, t) {
  if (t >= out.outAt[i]) return null;
  const f0 = out.first[i];
  const cnt = out.count[i];
  let lastPt = cnt > 0 ? out.segments[f0 * 4 + 2] : -1;
  for (let j = 0; j < cnt; j += 1) {
    const q = (f0 + j) * 4;
    const t0 = out.segments[q], t1 = out.segments[q + 1], a = out.segments[q + 2], b = out.segments[q + 3];
    if (t < t0) break;
    if (t <= t1) {
      const u = t1 > t0 ? (t - t0) / (t1 - t0) : 1;
      return [
        out.points[a * 3] + u * (out.points[b * 3] - out.points[a * 3]),
        out.points[a * 3 + 1] + u * (out.points[b * 3 + 1] - out.points[a * 3 + 1]),
        out.points[a * 3 + 2] + u * (out.points[b * 3 + 2] - out.points[a * 3 + 2]),
      ];
    }
    lastPt = b;
  }
  return lastPt >= 0 ? [out.points[lastPt * 3], out.points[lastPt * 3 + 1], out.points[lastPt * 3 + 2]] : null;
}

function interpolateBand(table, d) {
  if (d <= table[0].d) return table[0];
  for (let k = 1; k < table.length; k += 1) {
    if (d <= table[k].d) {
      const f = (d - table[k - 1].d) / (table[k].d - table[k - 1].d);
      return {
        p10: table[k - 1].p10 + f * (table[k].p10 - table[k - 1].p10),
        p50: table[k - 1].p50 + f * (table[k].p50 - table[k - 1].p50),
        p90: table[k - 1].p90 + f * (table[k].p90 - table[k - 1].p90),
      };
    }
  }
  return table.at(-1);
}

function ksTest(samples, cdf) {
  const s = samples.slice().sort((a, b) => a - b);
  const n = s.length;
  let d = 0;
  s.forEach((x, k) => {
    const f = cdf(x);
    d = Math.max(d, (k + 1) / n - f, f - k / n);
  });
  const lam = (Math.sqrt(n) + 0.12 + 0.11 / Math.sqrt(n)) * d;
  let p = 0;
  for (let k = 1; k <= 100; k += 1) p += 2 * (-1) ** (k - 1) * Math.exp(-2 * k * k * lam * lam);
  return { D: d, p: Math.min(1, Math.max(0, p)) };
}

// ------------------------------------------------------------------ Gate 0: Off-state & API contracts

test("G0a: off-state (omitted and graphMovement: false) is bit-identical to baseline 82bcd0f", () => {
  // Exact 82bcd0f baseline hashes frozen before implementation.
  const expected = {
    room16x8: "90CFCE76BA2D5A352C04C56789AB38A16E2A17DA9A34BC595E1D3CAC410693AC",
    busy6x20: "AFA36B99ADF5556DAF3DB0CE5873A881B1FC5F80CACCC9D9DBF266E17E716AD2",
    smokeCloses20x20: "6A7C44B7771DB9B057693972D861377430E89904614493ED926DCA9ED7FDECA5",
  };
  {
    const s1 = latticeRoom(16, 8, ["left"]);
    const opts = { exits: s1.exits, occupantArea: 1, seed: 1 };
    assert.equal(digestCrowd(simulateCrowd(s1.graph, opts)), expected.room16x8);
    assert.equal(digestCrowd(simulateCrowd(s1.graph, { ...opts, graphMovement: false })), expected.room16x8);
  }
  {
    const s2 = latticeRoom(6, 20, ["left"]);
    const vCorner = s2.graph.nodes.length / 3;
    const g2 = {
      ...s2.graph,
      nodes: Float32Array.from([...s2.graph.nodes, 3.0, 0.75, 9.5]),
      edges: Int32Array.from([...s2.graph.edges, vCorner, 5 * 20 + 19]),
      kinds: Uint8Array.from([...s2.graph.kinds, KIND_DOOR]),
    };
    const opts = { exits: [...s2.exits, vCorner], occupantArea: 0.25, seed: 2 };
    assert.equal(digestCrowd(simulateCrowd(g2, opts)), expected.busy6x20);
    assert.equal(digestCrowd(simulateCrowd(g2, { ...opts, graphMovement: false })), expected.busy6x20);
  }
  {
    const s3 = latticeRoom(20, 20, ["left", "right"]);
    const n3 = s3.graph.nodes.length / 3;
    const closes = new Float64Array(n3).fill(Infinity);
    closes[s3.exits[0]] = 10;
    const smoke = { K: 2, frameSeconds: 10, vis: new Float32Array(2 * n3).fill(3.0) };
    const opts = { exits: s3.exits, occupantArea: 1.5, seed: 3, closes, smoke, smokeSpeed: "frantzichNilsson" };
    assert.equal(digestCrowd(simulateCrowd(s3.graph, opts)), expected.smokeCloses20x20);
    assert.equal(digestCrowd(simulateCrowd(s3.graph, { ...opts, graphMovement: false })), expected.smokeCloses20x20);
  }
});

test("G0c: API-neutral contracts, accessibility routing, mobility headway, and simulateCrowd switch", () => {
  // Stair + ramp topology: stair-incapable wheelchair user must take the longer ramp.
  const topo = createGraphTopology({
    vertices: [
      { x: 0, y: 3, z: 0, kind: "room" },
      { x: 10, y: 0, z: 0, kind: "exit", isExit: true, doorWidth: 2.0 },
      { x: 0, y: 0, z: 15, kind: "junction" },
    ],
    edges: [
      { src: 0, dst: 1, length: 10.44, width: 1.2, kind: "stair", slope: -3 },
      { src: 0, dst: 2, length: 15.3, width: 1.5, kind: "ramp", slope: -3 },
      { src: 2, dst: 1, length: 18.0, width: 1.5, kind: "corridor", slope: 0 },
    ],
  });
  const res = runNavCrowd(topo, {
    groups: [
      { nodes: [0], count: 1, speed: [1.0, 1.0], stairCapable: true },
      { nodes: [0], count: 1, speed: [1.0, 1.0], stairCapable: false, minClearWidth: 1.4, headwayWeight: 1.5 },
    ],
    start: [0, 0],
    spread: 0,
  });
  assert.equal(res.engine, "graph");
  assert.equal(res.inside, 0);
  // Agent 0 uses the 10.44 m stair; agent 1 uses the 33.3 m ramp+corridor.
  assert.ok(res.outAt[0] < 16, `stair walker ${res.outAt[0]}`);
  assert.ok(res.outAt[1] > 30, `wheelchair ramp walker ${res.outAt[1]}`);

  // Drop-in simulateCrowd switch with graphMovement: true wraps a lattice graph cleanly.
  const { graph, exits } = latticeRoom(10, 6, ["left"]);
  const wrapped = simulateCrowd(graph, { exits, occupantArea: 2, doorWidth: 1.0, graphMovement: true, seed: 2 });
  assert.equal(wrapped.engine, "graph");
  assert.equal(wrapped.inside, 0);
  assert.ok(wrapped.people > 0 && wrapped.lastOut > 0);
});

// ------------------------------------------------------------------ Gate 1: Tier 1 pure-graph laws

test("G1a: exact conservation, jam invariant, zero NaN, and step-vs-batch bit identity", () => {
  const topo = chainCorridor({ totalLength: 20, segments: 4, width: 1.5, doorWidth: 1.0 });
  const cfg = { groups: [{ edges: [0, 1, 2, 3], count: 60 }], speed: FREE_SPEED, spread: 0.2, start: [0, 5], seed: 11 };

  const batch = runNavCrowd(topo, cfg);
  const state = initNavCrowd(topo, cfg);
  while (state.left > 0 && state.time < state.config.horizon - 1e-9) {
    const m = stepNavCrowd(state, Math.min(state.config.dt, state.config.horizon - state.time));
    assert.equal(m.exited + m.inside, state.people);
    for (let b = 0; b < topo.bins.total; b += 1) {
      assert.ok(Number.isFinite(state.binOcc[b]) && state.binOcc[b] >= -1e-9);
      assert.ok(state.binOcc[b] <= state.binJam[b] + 1e-6, `bin ${b} exceeded jam ${state.binOcc[b]} > ${state.binJam[b]}`);
    }
  }
  const stepped = finalizeNavCrowd(state);
  assert.equal(stepped.inside, 0);
  assert.equal(digestCrowd(stepped), digestCrowd(batch));
});

test("G1b: subdivision invariance across 1x20 m, 4x5 m, and 40x0.5 m corridors (<= 2% lastOut, <= 3% J_s)", () => {
  const runs = [1, 4, 40].map((segments) => {
    const topo = chainCorridor({ totalLength: 20, segments, width: 2.0, doorWidth: 2.0 });
    const allEdges = Array.from({ length: segments }, (_, e) => e);
    const r = runNavCrowd(topo, {
      groups: [{ edges: allEdges, count: 100 }],
      speed: FREE_SPEED,
      spread: 0,
      start: [0, 0],
      doorWidth: 2.0,
      passageFlow: true,
      seed: 1,
      uniformPlacement: true,
    });
    assert.equal(r.inside, 0);
    return { segments, lastOut: r.lastOut, flow: steadyFlow(r.outAt) };
  });
  const base = runs[0];
  for (const r of runs.slice(1)) {
    const relT = Math.abs(r.lastOut - base.lastOut) / base.lastOut;
    const relJ = Math.abs(r.flow - base.flow) / base.flow;
    assert.ok(relT <= 0.02, `${r.segments} segs lastOut ${r.lastOut} vs ${base.lastOut} (${(relT * 100).toFixed(2)}%)`);
    assert.ok(relJ <= 0.03, `${r.segments} segs J_s ${r.flow} vs ${base.flow} (${(relJ * 100).toFixed(2)}%)`);
  }
});

test("G1c: 37 deg skewed corridor agrees with 0 deg axis-aligned corridor within <= 1%", () => {
  const runAngle = (deg) => {
    const topo = chainCorridor({ totalLength: 20, segments: 2, width: 1.5, angleRad: (deg * Math.PI) / 180, doorWidth: 1.2 });
    const r = runNavCrowd(topo, {
      groups: [{ edges: [0, 1], count: 60 }],
      speed: FREE_SPEED,
      spread: 0,
      start: [0, 0],
      doorWidth: 1.2,
      seed: 5,
    });
    assert.equal(r.inside, 0);
    return { lastOut: r.lastOut, flow: steadyFlow(r.outAt) };
  };
  const a0 = runAngle(0);
  const a37 = runAngle(37);
  assert.ok(Math.abs(a37.lastOut - a0.lastOut) / a0.lastOut <= 0.01);
  assert.ok(Math.abs(a37.flow - a0.flow) / a0.flow <= 0.01);
});

test("G1d: weighted fair-queue merge shares 45% to 55% symmetrically without starvation", () => {
  const topo = createGraphTopology({
    vertices: [
      { x: 0, y: 0, z: -10, kind: "room" },
      { x: 0, y: 0, z: 10, kind: "room" },
      { x: 10, y: 0, z: 0, kind: "door", doorWidth: 1.0 },
      { x: 15, y: 0, z: 0, kind: "exit", isExit: true, doorWidth: 2.0 },
    ],
    edges: [
      { src: 0, dst: 2, length: 12, width: 2.0, kind: "room" },
      { src: 1, dst: 2, length: 12, width: 2.0, kind: "room" },
      { src: 2, dst: 3, length: 5, width: 2.0, kind: "room" },
    ],
  });
  const r = runNavCrowd(topo, {
    groups: [
      { edges: [0], count: 30 },
      { edges: [1], count: 30 },
    ],
    speed: FREE_SPEED,
    spread: 0,
    start: [0, 0],
    uniformPlacement: true,
    seed: 1,
  });
  assert.equal(r.inside, 0);
  const splits = r.edgeStats.mergeSplits[2];
  assert.ok(splits, "merge statistics recorded at vertex 2");
  const c0 = splits[0] ?? 0, c1 = splits[1] ?? 0;
  const share0 = c0 / (c0 + c1);
  assert.ok(c0 + c1 >= 40, `simultaneous merge count ${c0 + c1}`);
  assert.ok(share0 >= 0.45 && share0 <= 0.55, `merge share ${share0} outside [0.45, 0.55]`);
});

test("G1e: mid-edge fire station closing blocks initial route, reverses mid-edge agent, and reports clipped coverage", () => {
  const topo = createGraphTopology({
    vertices: [
      { x: 0, y: 0, z: 0, kind: "junction" },
      { x: 12, y: 0, z: 0, kind: "exit", isExit: true, doorWidth: 2.0 },
      { x: -12, y: 0, z: 0, kind: "exit", isExit: true, doorWidth: 2.0 },
    ],
    edges: [
      { src: 0, dst: 1, length: 12, width: 2.0, kind: "corridor" },
      { src: 0, dst: 2, length: 12, width: 2.0, kind: "corridor" },
    ],
    binLength: 1.0,
  });

  // Case 1: Mid-edge station s = 6..7 m (bin 6 on edge 0) closes at t = 0 -> agent at v0 takes exit 2.
  const stationCloses0 = new Float64Array(topo.bins.total).fill(Infinity);
  stationCloses0[6] = 0;
  const haz0 = createHazardField(topo, { stationCloses: stationCloses0 });
  assert.equal(haz0.closesEdge(0), 0);
  assert.equal(haz0.closesEdge(1), Infinity);
  const r0 = runNavCrowd(topo, { groups: [{ nodes: [0], count: 1 }], speed: 1.0, spread: 0, start: [0, 0], choice: "nearest" }, haz0);
  assert.equal(r0.inside, 0);
  assert.equal(r0.exitOf[0], 2);

  // Case 2: Mid-edge station closes at t = 2 s while agent is already walking along edge 0 -> reverses and exits at 2.
  const stationCloses2 = new Float64Array(topo.bins.total).fill(Infinity);
  stationCloses2[6] = 2.0;
  const haz2 = createHazardField(topo, { stationCloses: stationCloses2 });
  const r2 = runNavCrowd(topo, {
    groups: [{ edges: [0], count: 1 }],
    speed: 1.0,
    spread: 0,
    start: [0, 0],
    uniformPlacement: true,
    choice: "nearest",
    replan: 1,
  }, haz2);
  // Agent starts at s = 6 m (bin 6) if uniformPlacement puts it at midpoint -> place in first quarter via 2-seg edge instead.
  const topo2 = createGraphTopology({
    vertices: [
      { x: 0, y: 0, z: 0, kind: "junction" },
      { x: 12, y: 0, z: 0, kind: "exit", isExit: true, doorWidth: 2.0 },
      { x: -12, y: 0, z: 0, kind: "exit", isExit: true, doorWidth: 2.0 },
    ],
    edges: [
      { src: 0, dst: 1, length: 12, width: 2.0, kind: "corridor" },
      { src: 0, dst: 2, length: 12, width: 2.0, kind: "corridor" },
    ],
    binLength: 1.0,
  });
  const scMid = new Float64Array(topo2.bins.total).fill(Infinity);
  scMid[6] = 3.0; // bin [6, 7] m closes at t = 3.0 s; agent starts at v0 and reaches s = 3 m by t = 3 s, reverses before bin 6!
  const hazMid = createHazardField(topo2, { stationCloses: scMid });
  const rMid = runNavCrowd(topo2, {
    groups: [{ nodes: [0], count: 1, exit: 1 }],
    speed: 1.0,
    spread: 0,
    start: [0, 0],
    choice: "nearest",
    replan: 1,
  }, hazMid);
  assert.equal(rMid.inside, 0, "mid-edge reversing agent must exit safely");
  assert.equal(rMid.cutOff, 0);
  assert.equal(rMid.exitOf[0], 2);

  // Case 3: Clipped fire domain box covering only edge 0 (x in [0, 12]) reports exact coverage and clear air outside.
  const hazClip = createHazardField(topo, {
    domainBox: { lo: [0, -1, -2], hi: [12, 5, 2] },
    sample: () => ({ T: 40, vis: 5.0, co: 100 }),
  });
  assert.equal(hazClip.coverage.clipped, true);
  assert.equal(hazClip.coverage.stationsInside, 12);
  assert.equal(hazClip.coverage.stationsTotal, 24);
  assert.equal(hazClip.coverage.stationShare, 0.5);
  assert.equal(hazClip.sampleEdge(0, 0.5, 1).inDomain, 1);
  assert.equal(hazClip.sampleEdge(1, 0.5, 1).inDomain, 0);
  assert.equal(hazClip.sampleEdge(1, 0.5, 1).T, 20);
  void r2;
});

// ------------------------------------------------------------------ Gate 2: Tier 2 RiMEA / NIST / SFPE

test("G2a: unimpeded corridor (0 & 45 deg), stair up/down, and RiMEA-6 cornering", () => {
  // RiMEA-1 (1.33 m/s) & NIST-Verif.2.1 (1.0 m/s) at 0 and 45 deg.
  for (const angleDeg of [0, 45]) {
    const topo = chainCorridor({ totalLength: 40, segments: 1, width: 2.0, angleRad: (angleDeg * Math.PI) / 180, doorWidth: 2.0 });
    const r1 = runNavCrowd(topo, { groups: [{ nodes: [0], count: 1 }], speed: 1.33, spread: 0, start: [0, 0], choice: "nearest" });
    assert.ok(Math.abs(r1.outAt[0] - 40 / 1.33) / (40 / 1.33) <= 0.01);
    const r2 = runNavCrowd(topo, { groups: [{ nodes: [0], count: 1 }], speed: 1.0, spread: 0, start: [0, 0], choice: "nearest" });
    assert.ok(Math.abs(r2.outAt[0] - 40) / 40 <= 0.01);
  }

  // RiMEA-2 (stair up), RiMEA-3 (stair down), NIST-Verif.2.2, RiMEA-13 (down > up).
  const stairTopo = (up) => createGraphTopology({
    vertices: [
      { x: 0, y: 0, z: 0, kind: "stair_landing" },
      { x: 8.43, y: up ? 5.37 : -5.37, z: 0, kind: "exit", isExit: true, doorWidth: 2.0 },
    ],
    edges: [{ src: 0, dst: 1, length: 10, width: 2.0, kind: "stair", slope: up ? 5.37 : -5.37 }],
  });
  const vStairDown = FREE_SPEED * (SFPE.kStair / SFPE.k);
  const vStairUp = vStairDown * STAIR_UP;
  const rUp = runNavCrowd(stairTopo(true), { groups: [{ nodes: [0], count: 1 }], speed: FREE_SPEED, spread: 0, start: [0, 0] });
  const rDown = runNavCrowd(stairTopo(false), { groups: [{ nodes: [0], count: 1 }], speed: FREE_SPEED, spread: 0, start: [0, 0] });
  assert.ok(Math.abs(rUp.outAt[0] - 10 / vStairUp) / (10 / vStairUp) <= 0.01);
  assert.ok(Math.abs(rDown.outAt[0] - 10 / vStairDown) / (10 / vStairDown) <= 0.01);
  assert.ok(rDown.outAt[0] < rUp.outAt[0], "stair down faster than up (RiMEA-13)");

  // RiMEA-6 cornering: 20 persons around a 90 deg corner with zero points outside walls.
  const cornerTopo = createGraphTopology({
    vertices: [
      { x: 0, y: 0, z: 1, kind: "room" },
      { x: 6, y: 0, z: 1, kind: "junction" },
      { x: 11, y: 0, z: 1, kind: "junction" },
      { x: 11, y: 0, z: 12, kind: "exit", isExit: true, doorWidth: 2.0 },
    ],
    edges: [
      { src: 0, dst: 1, length: 6, width: 2.0, kind: "corridor" },
      { src: 1, dst: 2, length: 5, width: 2.0, kind: "corridor" },
      { src: 2, dst: 3, length: 11, width: 2.0, kind: "corridor" },
    ],
  });
  const rCorner = runNavCrowd(cornerTopo, { groups: [{ edges: [0], count: 20 }], speed: 1.0, spread: 0, start: [0, 0], seed: 1, leaveAtExit: true });
  assert.equal(rCorner.inside, 0);
  const insideL = (x, z) => (x >= -1e-6 && x <= 12 + 1e-6 && z >= -1e-6 && z <= 2 + 1e-6) || (x >= 10 - 1e-6 && x <= 12 + 1e-6 && z >= -1e-6 && z <= 12.1);
  for (let i = 0; i < rCorner.people; i += 1) {
    for (let t = 0; t < rCorner.outAt[i]; t += 0.5) {
      const p = agentPosAt(rCorner, i, t);
      if (p) assert.ok(insideL(p[0], p[2]), `point (${p[0]}, ${p[2]}) outside corner walls`);
    }
  }
});

test("G2b: NIST-Verif.5.2, SFPE door/corridor/stair capacities, RiMEA-12b/12d, and wide-door non-starvation", () => {
  // NIST-Verif.5.2: 100 persons through 1.0 m door.
  const roomDoor = createGraphTopology({
    vertices: [
      { x: 0, y: 0, z: 0, kind: "room" },
      { x: 8, y: 0, z: 0, kind: "exit", isExit: true, doorWidth: 1.0 },
    ],
    edges: [{ src: 0, dst: 1, length: 8, width: 5.0, kind: "room" }],
  });
  const r52 = runNavCrowd(roomDoor, { groups: [{ edges: [0], count: 100 }], doorWidth: 1.0, start: [0, 0], seed: 1 });
  assert.equal(r52.inside, 0);
  const ts = Array.from(r52.outAt).sort((a, b) => a - b);
  const meanFlow52 = (ts.length - 1) / (ts.at(-1) - ts[0]);
  let peak10 = 0;
  for (let k = 0; k < ts.length; k += 1) {
    let m = k;
    while (m + 1 < ts.length && ts[m + 1] - ts[k] <= 10) m += 1;
    peak10 = Math.max(peak10, (m - k) / 10);
  }
  assert.ok(peak10 <= 1.33, `peak 10s flow ${peak10}`);
  assert.ok(Math.abs(meanFlow52 - 0.921) / 0.921 <= 0.05, `mean flow ${meanFlow52}`);

  // SFPE flows: 1 m door (0.921), 1 m corridor (0.789), 1 m stair down (0.710), stairs monotone 1.0 < 1.2 < 2.4 m.
  const passageTest = (kind, width, slope = 0, doorW = 5.0) => {
    const topo = createGraphTopology({
      vertices: [
        { x: 0, y: 0, z: 0, kind: "room" },
        { x: 10, y: 0, z: 0, kind: kind === "door" ? "door" : "junction", doorWidth: kind === "door" ? width : 0 },
        { x: 15, y: slope, z: 0, kind: "exit", isExit: true, doorWidth: doorW },
      ],
      edges: [
        { src: 0, dst: 1, length: 10, width: 10.0, kind: "room" },
        { src: 1, dst: 2, length: 5, width: kind === "door" ? 10.0 : width, kind: kind === "door" ? "room" : kind, slope },
      ],
    });
    const r = runNavCrowd(topo, { groups: [{ edges: [0], count: 150 }], doorWidth: doorW, start: [0, 0], seed: 1, horizon: 1200 });
    assert.equal(r.inside, 0);
    return { flow: steadyFlow(r.outAt), lastOut: r.lastOut };
  };
  const door1 = passageTest("door", 1.0);
  const corr1 = passageTest("corridor", 1.0);
  const stair1 = passageTest("stair", 1.0, -3.0);
  const stair12 = passageTest("stair", 1.2, -3.0);
  const stair24 = passageTest("stair", 2.4, -3.0);
  assert.ok(Math.abs(door1.flow - 0.921) / 0.921 <= 0.05, `door1 ${door1.flow}`);
  assert.ok(Math.abs(corr1.flow - 0.789) / 0.789 <= 0.05, `corr1 ${corr1.flow}`);
  assert.ok(Math.abs(stair1.flow - 0.710) / 0.710 <= 0.05, `stair1 ${stair1.flow}`);
  assert.ok(stair1.flow < stair12.flow && stair12.flow < stair24.flow, "stair flow monotone with width");

  // RiMEA-12b: 5 m corridor slower than 1 m door; RiMEA-12d: 0.8 < 1.0 < 1.2 m monotone.
  assert.ok(corr1.lastOut > door1.lastOut, "RiMEA-12b long corridor slower than short door");
  const d08 = passageTest("door", 0.8).flow;
  const d12 = passageTest("door", 1.2).flow;
  assert.ok(d08 < door1.flow && door1.flow < d12, "RiMEA-12d monotone");

  // Wide-door holding-room non-starvation: 5.0 m exit >= 0.95 * 2.4 m exit.
  const wideTest = (dw) => {
    const topo = createGraphTopology({
      vertices: [
        { x: 0, y: 0, z: 0, kind: "room" },
        { x: 10, y: 0, z: 0, kind: "exit", isExit: true, doorWidth: dw },
      ],
      edges: [{ src: 0, dst: 1, length: 10, width: 10.0, kind: "room" }],
    });
    const r = runNavCrowd(topo, { groups: [{ edges: [0], count: 200 }], doorWidth: dw, start: [0, 0], seed: 2 });
    return steadyFlow(r.outAt);
  };
  const j24 = wideTest(2.4);
  const j50 = wideTest(5.0);
  assert.ok(j50 >= 0.95 * j24, `wide door starvation: J(5.0)=${j50} vs J(2.4)=${j24}`);
});

test("G2c: NIST-Verif.4.1 dynamic exit closing, RiMEA-10 assignment, RiMEA-11 quickest, and RiMEA-5 pre-movement", () => {
  // NIST-Verif.4.1 (1 s & 10 s close): 0 crossings after close, 100% exit.
  const twoExitRoom = createGraphTopology({
    vertices: [
      { x: 0, y: 0, z: 0, kind: "exit", isExit: true, doorWidth: 1.0 },
      { x: 5, y: 0, z: 0, kind: "room" },
      { x: 10, y: 0, z: 0, kind: "exit", isExit: true, doorWidth: 1.0 },
    ],
    edges: [
      { src: 0, dst: 1, length: 5, width: 10.0, kind: "room" },
      { src: 1, dst: 2, length: 5, width: 10.0, kind: "room" },
    ],
  });
  for (const tClose of [1, 10]) {
    const closes = new Float64Array(3).fill(Infinity);
    closes[0] = tClose;
    const r = runNavCrowd(twoExitRoom, { groups: [{ edges: [0, 1], count: 80 }], start: [0, 0], seed: 1, replan: 1 }, { closes });
    assert.equal(r.inside, 0);
    for (let i = 0; i < r.people; i += 1) {
      if (r.exitOf[i] === 0) assert.ok(r.outAt[i] < tClose + 1e-6, `exited closed exit 0 at ${r.outAt[i]} >= ${tClose}`);
    }
  }

  // RiMEA-10: assigned exits 100% obeyed.
  const rAssign = runNavCrowd(twoExitRoom, {
    groups: [
      { edges: [0], count: 15, exit: 2 },
      { edges: [1], count: 15, exit: 0 },
    ],
    start: [0, 0],
    seed: 2,
  });
  assert.equal(rAssign.inside, 0);
  for (let i = 0; i < rAssign.people; i += 1) {
    assert.equal(rAssign.exitOf[i], rAssign.groupOf[i] === 0 ? 2 : 0);
  }

  // RiMEA-11: quickest vs nearest on congested asymmetric room.
  const asym = createGraphTopology({
    vertices: [
      { x: 0, y: 0, z: 0, kind: "room" },
      { x: 15, y: 0, z: 0, kind: "exit", isExit: true, doorWidth: 1.0 },
      { x: 25, y: 0, z: 0, kind: "exit", isExit: true, doorWidth: 1.0 },
    ],
    edges: [
      { src: 0, dst: 1, length: 15, width: 10.0, kind: "room" },
      { src: 0, dst: 2, length: 25, width: 10.0, kind: "room" },
    ],
  });
  const rNear = runNavCrowd(asym, { groups: [{ edges: [0], count: 120 }], start: [0, 0], choice: "nearest", seed: 1 });
  const rQuick = runNavCrowd(asym, { groups: [{ edges: [0], count: 120 }], start: [0, 0], choice: "quickest", seed: 1 });
  const share1 = Array.from(rQuick.exitOf).filter((x) => x === 1).length / rQuick.people;
  assert.ok(share1 > 0.5 && share1 < 1.0, `quickest exit1 share ${share1}`);
  assert.ok(rQuick.longestWait > 0, `longestWait ${rQuick.longestWait}`);
  assert.ok(rQuick.lastOut < rNear.lastOut, `quickest ${rQuick.lastOut} should beat nearest ${rNear.lastOut}`);

  // RiMEA-5 / NIST-Verif.1.1: pre-movement uniform [10, 100] s.
  const firstMoves = [];
  for (let seed = 1; seed <= 10; seed += 1) {
    const r = runNavCrowd(twoExitRoom, { groups: [{ edges: [0], count: 10 }], preMovement: [10, 100], alarm: 30, seed });
    for (let i = 0; i < r.people; i += 1) {
      const t0 = r.segments[r.first[i] * 4];
      assert.ok(t0 >= r.startAt[i] - 1e-6);
      firstMoves.push(t0 - 30);
    }
  }
  assert.ok(Math.min(...firstMoves) >= 10 - 1e-6 && Math.max(...firstMoves) <= 100 + 1e-6);
  assert.ok(ksTest(firstMoves, (x) => Math.min(1, Math.max(0, (x - 10) / 90))).p > 0.05);
});

// ------------------------------------------------------------------ Gate 3: Tier 3 Fundamental Diagram

test("G3a: RiMEA-4 wide corridor (10 m x 100 m) matches analytical SFPE within +/- 10%", () => {
  const topo = chainCorridor({ totalLength: 100, segments: 1, width: 10.0, doorWidth: 10.0, kind: "room" });
  const sfpeRef = (rho) => (rho <= 0.54 ? FREE_SPEED : SFPE.k * (1 - SFPE.a * rho));
  for (const rho of [0.5, 1.0, 2.0, 3.0]) {
    const people = Math.round(rho * 1000);
    const r = runNavCrowd(topo, {
      groups: [{ edges: [0], count: people }],
      speed: FREE_SPEED,
      spread: 0,
      doorWidth: 10.0,
      start: [0, 0],
      uniformPlacement: true,
      seed: 1,
      horizon: 45,
      sampleInterval: 1.0,
    });
    const vs = [];
    for (let t = 10; t <= 30; t += 2) {
      for (let i = 0; i < r.people; i += 1) {
        const p = agentPosAt(r, i, t);
        if (!p || p[0] < 45 || p[0] > 55) continue;
        const q = agentPosAt(r, i, t + 1);
        if (q) vs.push(q[0] - p[0]);
      }
    }
    const meanV = vs.reduce((a, b) => a + b, 0) / vs.length;
    const ref = sfpeRef(rho);
    assert.ok(Math.abs(meanV - ref) / ref <= 0.10, `RiMEA-4 rho=${rho}: v=${meanV.toFixed(3)} vs SFPE ${ref.toFixed(3)}`);
  }
});

test("G3b: RiMEA-16 single-file corridor hits >= 12/14 inside 10-90% band under weidmann and matches SFPE under default", () => {
  const topo = chainCorridor({ totalLength: 200, segments: 1, width: 0.5, doorWidth: 5.0, kind: "room" });
  let inBandWeidmann = 0;
  for (const profile of [{ speed: 1.0, spread: 0 }, { speed: FREE_SPEED, spread: 0.25 }]) {
    for (const d1D of [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75]) {
      const people = Math.round(d1D * 200);
      const rW = runNavCrowd(topo, {
        groups: [{ edges: [0], count: people }],
        speed: profile.speed,
        spread: profile.spread,
        fd: "weidmann",
        doorWidth: 5.0,
        start: [0, 0],
        uniformPlacement: true,
        seed: 1,
        horizon: 55,
        sampleInterval: 1.0,
      });
      const vs = [];
      for (let i = 0; i < rW.people; i += 1) {
        const p10 = agentPosAt(rW, i, 10), p40 = agentPosAt(rW, i, 40);
        if (!p10 || !p40 || p10[0] < 40 || p10[0] > 80) continue;
        vs.push((p40[0] - p10[0]) / 30);
      }
      const vMean = vs.reduce((a, b) => a + b, 0) / vs.length;
      const band = interpolateBand(RIMEA16_ROWS, d1D);
      if (vMean >= band.p10 && vMean <= band.p90) inBandWeidmann += 1;

      if (profile.spread === 0) {
        const rS = runNavCrowd(topo, {
          groups: [{ edges: [0], count: people }],
          speed: 1.0,
          spread: 0,
          fd: "sfpe",
          doorWidth: 5.0,
          start: [0, 0],
          uniformPlacement: true,
          seed: 1,
          horizon: 55,
          sampleInterval: 1.0,
        });
        const vsS = [];
        for (let i = 0; i < rS.people; i += 1) {
          const p10 = agentPosAt(rS, i, 10), p40 = agentPosAt(rS, i, 40);
          if (!p10 || !p40 || p10[0] < 40 || p10[0] > 80) continue;
          vsS.push((p40[0] - p10[0]) / 30);
        }
        const vS = vsS.reduce((a, b) => a + b, 0) / vsS.length;
        const refS = edgeSpeed(d1D * 2, { own: 1.0, fd: "sfpe" });
        assert.ok(Math.abs(vS - refS) / refS <= 0.10, `RiMEA-16 SFPE d=${d1D}: v=${vS.toFixed(3)} vs ${refS.toFixed(3)}`);
      }
    }
  }
  assert.ok(inBandWeidmann >= 12, `RiMEA-16 weidmann in-band ${inBandWeidmann}/14 < 12`);
});

// ------------------------------------------------------------------ Gate 4: Tier 4 Smoke & Lagrangian FED

test("G4a: NIST-Verif.2.5 + akizukiDark + fridolf2019 smoke-coupled speeds within <= 1%", () => {
  const topo = chainCorridor({ totalLength: 100, segments: 1, width: 2.0, doorWidth: 1.0 });
  const pureFN = (v0, K) => v0 * Math.max(0.1, 1 + (-0.057 / 0.706) * K);
  for (const v0 of [1.25, 1.0, 0.5]) {
    for (const K of [0, 0.5, 1.0, 3.0, 7.5]) {
      const haz = K > 0 ? createHazardField(topo, { sample: () => ({ T: 20, vis: 3 / K, co: 0 }) }) : null;
      const r = runNavCrowd(topo, { groups: [{ nodes: [0], count: 1 }], speed: v0, spread: 0, start: [0, 0], smokeSpeed: K > 0 ? "frantzichNilsson" : null, horizon: 3000 }, haz);
      const v = 100 / r.outAt[0];
      const ref = K > 0 ? pureFN(v0, K) : v0;
      assert.ok(Math.abs(v - ref) / ref <= 0.01, `FN v0=${v0} K=${K}: ${v.toFixed(4)} vs ${ref.toFixed(4)}`);
    }
  }

  const akizukiRef = { 0.5: 0.92, 1.0: 0.86, 1.5: 0.63 };
  for (const [Kstr, share] of Object.entries(akizukiRef)) {
    const K = Number(Kstr);
    const haz = createHazardField(topo, { sample: () => ({ T: 20, vis: 3 / K, co: 0 }) });
    const r = runNavCrowd(topo, { groups: [{ nodes: [0], count: 1 }], speed: 1.2, spread: 0, start: [0, 0], smokeSpeed: "akizukiDark", horizon: 2000 }, haz);
    const v = 100 / r.outAt[0];
    assert.ok(Math.abs(v - 1.2 * share) / (1.2 * share) <= 0.01);
  }

  for (const vis of [1.5, 3.0]) {
    const haz = createHazardField(topo, { sample: () => ({ T: 20, vis, co: 0 }) });
    const r = runNavCrowd(topo, { groups: [{ nodes: [0], count: 1 }], speed: FREE_SPEED, spread: 0, start: [0, 0], smokeSpeed: "fridolf2019", horizon: 2000 }, haz);
    const v = 100 / r.outAt[0];
    const ref = vis >= 3.0 ? FREE_SPEED : Math.max(0.2, FREE_SPEED - 0.34 * (3 - vis));
    assert.ok(Math.abs(v - ref) / ref <= 0.01, `fridolf2019 vis=${vis}: ${v.toFixed(4)} vs ${ref.toFixed(4)}`);
  }
});

test("G4b: Lagrangian ISO 13571 & Purser FED exact analytical match (<= 1%) and transient smoke wave", () => {
  const topo = chainCorridor({ totalLength: 40, segments: 1, width: 2.0, doorWidth: 2.0 });
  const steadySample = () => ({ T: 55, vis: 3.0, co: 500, co2: 3.0, o2: 17.0 });
  const haz = createHazardField(topo, { sample: steadySample });

  for (const doseForm of [DOSE_ISO, DOSE_PURSER]) {
    const r = runNavCrowd(topo, {
      groups: [{ nodes: [0], count: 1 }],
      speed: 1.0,
      spread: 0,
      start: [0, 0],
      smokeSpeed: "frantzichNilsson",
      doseForm,
      activity: "light",
    }, haz);
    const vExp = 1.0 * (1 + (-0.057 / 0.706) * 1.0);
    const tExp = 40 / vExp;
    const hExp = heatRate(55) * (tExp / 60);
    const gExp = asphyxiantRate(500, 3.0, 17.0, doseForm, "light") * (tExp / 60);
    assert.ok(Math.abs(r.fedHeat[0] - hExp) / hExp <= 0.01, `fedHeat ${r.fedHeat[0]} vs ${hExp}`);
    assert.ok(Math.abs(r.fedGas[0] - gExp) / gExp <= 0.01, `fedGas (${doseForm}) ${r.fedGas[0]} vs ${gExp}`);
  }

  // Transient moving smoke wave passing x <= 1.5 * t for t >= 5 s.
  const hazWave = createHazardField(topo, {
    sample: (x, _y, _z, t) => (t >= 5 && x <= 1.5 * t ? { T: 50, vis: 2.0, co: 400, co2: 2.5, o2: 18.0 } : { T: 20, vis: 100, co: 0, co2: 0, o2: 20.9 }),
  });
  const rClear = runNavCrowd(topo, { groups: [{ nodes: [0], count: 1 }], speed: 1.0, spread: 0, start: [0, 0], smokeSpeed: "frantzichNilsson" });
  const rWave = runNavCrowd(topo, { groups: [{ nodes: [0], count: 1 }], speed: 1.0, spread: 0, start: [0, 0], smokeSpeed: "frantzichNilsson" }, hazWave);
  assert.ok(rWave.outAt[0] > rClear.outAt[0], "transient wave slows agent");
  assert.ok(rWave.fedHeat[0] > 0 && rWave.fedGas[0] > 0, "transient wave elevates FED > 0");
  assert.equal(rClear.fedHeat[0], 0);
  assert.equal(rClear.fedGas[0], 0);

  // Sanity check exported helpers.
  assert.ok(NAV_DEFAULTS.k === 1.4 && VERTEX_KIND.EXIT === 4 && EDGE_KIND.STAIR === 3);
  assert.ok(elementCapacity(1.0, VERTEX_KIND.DOOR) > 0.9 && elementCapacity(1.0, EDGE_KIND.STAIR) > 0.7);
  assert.ok(typeof simulateGraphCrowd === "function" && typeof topologyFromGraph === "function");
});
