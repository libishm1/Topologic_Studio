/**
 * Pure-function unit tests targeting uncovered branches in fire.js, fdsImport.js,
 * gasRadiation.js, wallMaterials.js, and smokeControl.js.
 */
import test from "node:test";
import assert from "node:assert/strict";

import { AMBIENT, hazardWeights, runFire } from "./fire.js";
import { parsePlot3d, smokeFromPlot3d } from "./fdsImport.js";
import { GAS_TABLE, albdf, albdfInverse, fetchGasTables, gasTablesFrom } from "./gasRadiation.js";
import { WALL_MATERIALS, buildLayeredMaterial, mapIfcMaterial, resolveWallMaterials } from "./wallMaterials.js";
import { collectSmokeExhaustDevices, smokeExhaustCardLine } from "./smokeControl.js";
import { WALL_NODES_MAX } from "./flamescapes.js";
import { MATERIALS } from "./voxelize.js";

test("fire.js hazardWeights scales edge lengths linearly by above-ambient hazard and guards non-finite values", () => {
  const graph = {
    nodes: Float32Array.from([0, 0, 0, 2, 0, 0, 5, 0, 0]),
    edges: Uint32Array.from([0, 1, 1, 2]),
  };

  // Null temps or alpha <= 0 returns raw Euclidean edge lengths.
  assert.deepEqual([...hazardWeights(graph, null, 2)], [2, 3]);
  assert.deepEqual([...hazardWeights(graph, Float32Array.from([120, 120, 120]), 0)], [2, 3]);

  // Edge 0-1: avg temp = 70 C -> h = (70 - 20)/100 = 0.5 -> 2 * (1 + 4 * 0.5) = 6.
  // Edge 1-2: avg temp = 10 C (below ambient) -> clamped to 0 -> base length 3.
  const w = hazardWeights(graph, Float32Array.from([70, 70, -50]), 4, AMBIENT, 100);
  assert.ok(Math.abs(w[0] - 6) < 1e-9);
  assert.ok(Math.abs(w[1] - 3) < 1e-9);

  // Non-finite temperatures add zero penalty so weights stay >= edge length.
  const wNan = hazardWeights(graph, Float32Array.from([NaN, 120, Infinity]), 5);
  assert.deepEqual([...wNan], [2, 3]);
});

test("fire.js runFire runs temperature model with lethality blocking, throws on missing zone frames, and closes cleanly", async () => {
  const graph = {
    nodes: Float32Array.from([
      0, 0, 0,
      2, 0, 0,
      4, 0, 0,
      2, 0, 3,
    ]),
    edges: Uint32Array.from([0, 1, 1, 2, 0, 3, 3, 2]),
  };

  assert.throws(
    () => runFire(graph, { model: "zone", firePoint: [0, 0, 0] }),
    /frames must be computed first/i,
  );

  const msgs = [];
  let doneCalled = false;
  await new Promise((resolve) => {
    const stream = runFire(
      graph,
      {
        model: "temperature",
        firePoint: [0, 0, 0],
        startPoint: [0, 0, 0],
        exitPoint: [4, 0, 0],
        exits: [2],
        maxSteps: 3,
        delayMs: 1,
        reroute: true,
        interval: 1,
        alpha: 2,
        lethality: 100,
      },
      {
        onMessage(msg) {
          msgs.push(msg);
        },
        onDone() {
          doneCalled = true;
          resolve();
        },
      },
    );
    assert.equal(typeof stream.close, "function");
    assert.equal(stream.closed, false);
  });

  assert.equal(doneCalled, true);
  assert.ok(msgs.some((m) => m.type === "temperature_step"));
  assert.ok(msgs.some((m) => m.type === "path_update"));

  // Stream waiting on an empty streamed zoneFrames iterator closes cleanly without emitting done.
  const late = [];
  const waitingIter = { next: () => ({ value: undefined, done: false }) };
  const waiting = runFire(
    graph,
    { model: "zone", firePoint: [0, 0, 0], zoneFrames: waitingIter, delayMs: 5 },
    { onMessage: (m) => late.push(m) },
  );
  // Let one tick run to hit the value === undefined branch, then close.
  await new Promise((r) => setTimeout(r, 15));
  waiting.close();
  assert.equal(waiting.closed, true);
  assert.equal(late.length, 0);
});

test("fdsImport.js smokeFromPlot3d builds smokeCloud from PLOT3D soot and skips solid cells", () => {
  // Build a valid binary PLOT3D buffer for a 2x2x2 scene grid -> 3x3x3 nodes, 5 quantities.
  const I = 3, J = 3, K = 3;
  const nodes = I * J * K;
  const q = new Float32Array(nodes * 5);
  // Quantity 1 = soot density (kg/m^3): set positive soot everywhere except node 0 negative (clamped to 0).
  for (let n = 0; n < nodes; n += 1) {
    q[n] = 80; // T (C)
    q[nodes + n] = n === 0 ? -0.01 : 0.002; // soot density -> strong opacity
  }

  const rec = (payloadBytes) => {
    const buf = new ArrayBuffer(8 + payloadBytes.byteLength);
    const v = new DataView(buf);
    v.setInt32(0, payloadBytes.byteLength, true);
    new Uint8Array(buf, 4, payloadBytes.byteLength).set(new Uint8Array(payloadBytes));
    v.setInt32(4 + payloadBytes.byteLength, payloadBytes.byteLength, true);
    return new Uint8Array(buf);
  };
  const r0 = rec(Int32Array.from([I, J, K]).buffer);
  const r1 = rec(Float32Array.from([0, 0, 0, 0]).buffer);
  const r2 = rec(q.buffer);
  const combined = new Uint8Array(r0.length + r1.length + r2.length);
  combined.set(r0, 0);
  combined.set(r1, r0.length);
  combined.set(r2, r0.length + r1.length);

  const plot3d = parsePlot3d(combined);
  const grid = { nx: 2, ny: 2, nz: 2, h: 0.5, origin: [0, 0, 0], axes: [0, 1, 2], upAxis: "y", cells: 8 };
  const solid = new Uint8Array(8);
  solid[0] = 1; // solid cell must be skipped
  const cloud = smokeFromPlot3d({ grid, solid }, plot3d, { block: 1, min: 0.01 });
  assert.equal(cloud.opacity.length, 7, "7 open cells should produce 7 smoke blocks at block=1");
  assert.equal(cloud.positions.length, 21);
  assert.equal(cloud.size, 0.5);
  for (const op of cloud.opacity) {
    assert.ok(op > 0 && op <= 255);
  }
});

test("gasRadiation.js albdfInverse round-trips monotone tables, clamps upper C edge, and validates inputs", async () => {
  // Wrong byte length throws clear error.
  assert.throws(() => gasTablesFrom(new ArrayBuffer(16)), /gas radiation tables need/i);
  await assert.rejects(() => fetchGasTables(""), /needs the gas radiation tables' URL/i);

  // Build a smooth, strictly increasing synthetic float32 table of exact GAS_TABLE.bytes size.
  const buf = new ArrayBuffer(GAS_TABLE.bytes);
  const f32 = new Float32Array(buf);
  const nC = GAS_TABLE.crossSections;
  const nCO2 = GAS_TABLE.co2;
  for (let i = 0; i < nCO2; i += 1) {
    const k = i % nC;
    f32[i] = 0.05 + 0.94 * (k / (nC - 1));
  }
  for (let i = 0; i < GAS_TABLE.h2o; i += 1) {
    const k = i % nC;
    f32[nCO2 + i] = 0.08 + 0.91 * (k / (nC - 1));
  }
  const M = gasTablesFrom(buf);

  // Upper-edge C clamping (cx >= C[70]) returns the table's upper-edge value.
  const topVal = albdf(M, 1e6, 600, 600, 0.1, 0.2);
  assert.ok(Math.abs(topVal - 0.99 * 0.99) < 1e-4);

  // albdfInverse returns 0 when F(1e-7) >= level, and round-trips interior levels to < 1e-4.
  assert.equal(albdfInverse(M, 0.001, 600, 600, 0.1, 0.2), 0);
  const target = 0.5;
  const invC = albdfInverse(M, target, 800, 600, 0.1, 0.2);
  assert.ok(invC > 0 && Number.isFinite(invC));
  const check = albdf(M, invC, 800, 600, 0.1, 0.2);
  assert.ok(Math.abs(check - target) < 1e-4, `expected F(invC)=${target}, got ${check}`);
});

test("wallMaterials.js compacts >WALL_NODES_MAX layers, falls back to name-only matching, and fills 5 inert slots", () => {
  // Exceed WALL_NODES_MAX with adjacent identical keys + distinct layers to exercise compactLayers.
  const manyLayers = [];
  for (let i = 0; i < WALL_NODES_MAX + 2; i += 1) {
    manyLayers.push({
      key: i < 2 ? "gypsum" : i % 2 === 0 ? "brick" : "concrete",
      thickness: 0.02,
    });
  }
  const built = buildLayeredMaterial(manyLayers, "Deep Wall");
  assert.ok(built.layers.length <= WALL_NODES_MAX - 1);
  // First two adjacent gypsum layers merged into 0.04 m.
  assert.equal(built.layers[0].thickness, 0.04);

  // Name-only matching (no layerSet) for matched and unmatched entries.
  const hit = mapIfcMaterial({ name: "Acoustic Gypsum Partition", materials: [] });
  assert.equal(hit.matched, true);
  assert.equal(hit.primaryKey, "gypsum");
  assert.equal(hit.material.rho, WALL_MATERIALS.gypsum.rho);

  const miss = mapIfcMaterial({ name: "MysteryCladding", materials: ["MysteryCladding", "UnknownCore"] });
  assert.equal(miss.matched, false);
  assert.deepEqual(miss.unmatchedNames, ["MysteryCladding", "UnknownCore"]);

  // Resolve 6 distinct material build-ups across <= 4 non-stone families + overflow to exercise leftover-slot filling and overflow.
  const dummyMesh = (id) => ({ itemId: id, positions: new Float32Array(9), indices: new Uint32Array([0, 1, 2]) });
  const geometry = {
    walls: [dummyMesh(1), dummyMesh(2), dummyMesh(3), dummyMesh(4), dummyMesh(5), dummyMesh(6)],
    floors: [],
    roofs: [],
    ceilings: [],
  };
  const semanticsMaterials = new Map([
    [1, { kind: "layerSet", name: "Wall A", layers: [{ name: "Gypsum", thickness: 0.015 }] }],
    [2, { kind: "layerSet", name: "Wall B", layers: [{ name: "Gypsum", thickness: 0.030 }] }],
    [3, { kind: "layerSet", name: "Wall C", layers: [{ name: "Brick", thickness: 0.100 }] }],
    [4, { kind: "layerSet", name: "Wall D", layers: [{ name: "Timber", thickness: 0.050 }] }],
    [5, { kind: "layerSet", name: "Wall E", layers: [{ name: "Glass", thickness: 0.012 }] }],
    [6, { kind: "layerSet", name: "Wall F", layers: [{ name: "Steel", thickness: 0.010 }] }],
  ]);
  const res = resolveWallMaterials(geometry, semanticsMaterials);
  assert.ok(res.inert.length <= MATERIALS);
  assert.equal(res.summary.elementsMatched, 6);
  assert.equal(res.summary.wallsMatched, 6);
  assert.ok(res.summary.overflowElements >= 1);
  assert.ok(res.summary.mergedBuildups >= 1);
  // Also exercise leftover-slot filling when only 2 families exist with 3 distinct build-ups.
  const twoFamily = resolveWallMaterials(
    { walls: [dummyMesh(1), dummyMesh(2), dummyMesh(3)], floors: [], roofs: [], ceilings: [] },
    new Map([
      [1, { kind: "layerSet", name: "G1", layers: [{ name: "Gypsum", thickness: 0.012 }] }],
      [2, { kind: "layerSet", name: "G2", layers: [{ name: "Gypsum", thickness: 0.025 }] }],
      [3, { kind: "layerSet", name: "B1", layers: [{ name: "Brick", thickness: 0.110 }] }],
    ]),
  );
  assert.equal(twoFamily.inert.length, 4); // stone slot 0 + 2 family reps + 1 extra distinct buildup
});

test("smokeControl.js falls back to smokeTerminals without fans and formats all card-line branches", () => {
  const devices = collectSmokeExhaustDevices(
    { smokeControl: { fans: [], smokeTerminals: [{ id: 10, name: "Atrium Grille", nominalAirFlowM3s: 1.5 }] } },
    [{ id: "mep-1", name: "MEP.ifc", semantics: { smokeControl: { smokeTerminals: [{ id: 11, type: "Exhaust", nominalAirFlowM3s: 0 }] } } }],
  );
  assert.equal(devices.length, 2);
  assert.equal(devices[0].kind, "terminal");
  assert.equal(devices[0].key, "main:10");
  assert.equal(devices[0].nominalAirFlowM3s, 1.5);
  assert.equal(devices[1].key, "mep-1:11");
  assert.equal(devices[1].nominalAirFlowM3s, null);

  assert.equal(smokeExhaustCardLine(null), null);
  assert.equal(smokeExhaustCardLine({ active: false }), null);

  const assumedOnly = smokeExhaustCardLine({
    active: true,
    placed: 1,
    total: 2,
    totalFlowM3s: 2.0,
    ifcFlowCount: 0,
    assumedFlowCount: 1,
    assumedFlowM3s: 2.0,
    startMode: "time",
    startDelayS: 30,
  });
  assert.ok(assumedOnly.includes("1 of 2 fans in grid"));
  assert.ok(assumedOnly.includes("assumed 2 m3/s per fan, not in IFC"));
  assert.ok(assumedOnly.includes("starts at 30 s"));

  const mixed = smokeExhaustCardLine({
    active: true,
    placed: 2,
    total: 2,
    totalFlowM3s: 5.5,
    ifcFlowCount: 1,
    assumedFlowCount: 1,
    assumedFlowM3s: 2.5,
    startMode: "detection",
  });
  assert.ok(mixed.includes("1 from IFC; 1 assumed at 2.5 m3/s each"));
  assert.ok(mixed.includes("starts on first smoke detection"));
});
