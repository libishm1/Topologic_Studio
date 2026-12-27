import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { topologicGraph } from "./topologicExport.js";
import { buildLatticeGraph, KIND_ESCALATOR } from "./lattice.js";
import { storedRunFromReplay, parseReplayBytes } from "./fdsReplay.js";
import { lod1ToEgressGeometry } from "./lod1.js";
import { buildScene, itemBurner, itemSuppression, itemResult, systemsRun } from "./flamescapesRun.js";
import { createSolver, burnerHeat } from "./flamescapes.js";
import { fuelsFor, designFireFor } from "./fireClasses.js";
import { FOAM, foamTimes, blanketAt } from "./suppressionSystems.js";
import * as S from "../../../tools/calibration/lib/stats.mjs";
import { summarise } from "../../../tools/calibration/validation-suite.mjs";
import * as C from "../../../tools/calibration/lib/crossing.mjs";
import { readValues, readTimes } from "../../../tools/calibration/lib/tenability-species.mjs";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const FE = path.resolve(HERE, "..", "..");
const REPO = path.resolve(FE, "..");

// ------------------------------------------------------------------ Item 2: P710-03

test("P710-03: topologicGraph omits blocked wall-crossing edges and preserves escalator kind", () => {
  // Two rooms on a 6 x 4 m floor separated by a solid interior wall at x = 2.75 (between columns 2.5 and 3.0).
  const rect = {
    itemId: 1,
    positions: Float32Array.from([0, 0, 0, 6, 0, 0, 6, 4, 0, 0, 4, 0]),
    indices: Uint32Array.from([0, 1, 2, 0, 2, 3]),
  };
  const corners = [];
  for (const z of [0, 3]) for (const [x, y] of [[2.7, -0.2], [2.8, -0.2], [2.8, 4.2], [2.7, 4.2]]) corners.push(x, y, z);
  const wallBox = {
    itemId: 2,
    positions: Float32Array.from(corners),
    indices: Uint32Array.from([
      0, 1, 2, 0, 2, 3, 4, 6, 5, 4, 7, 6,
      0, 4, 5, 0, 5, 1, 1, 5, 6, 1, 6, 2,
      2, 6, 7, 2, 7, 3, 3, 7, 4, 3, 4, 0,
    ]),
  };
  const built = buildLatticeGraph({
    floors: [rect],
    walls: [wallBox],
    stairs: [],
    doors: [],
    spaces: [],
    upAxis: "z",
    spacing: 0.5,
    agentHeight: 0.75,
  });
  const blockedCount = built.blocked.reduce((a, b) => a + (b ? 1 : 0), 0);
  assert.ok(blockedCount > 0, "fixture must have wall-blocked edges");

  const kinds = new Uint8Array(built.kinds);
  const escIdx = 0;
  kinds[escIdx] = KIND_ESCALATOR;

  const exported = topologicGraph({
    graph: {
      points: built.points,
      edges: built.edges,
      blocked: built.blocked,
      kinds,
      upAxis: "z",
      agentHeight: 0.75,
    },
  });
  const raw = JSON.parse(JSON.stringify(exported));
  const edgeList = Object.values(raw.edges);
  assert.equal(raw.properties.edge_count, edgeList.length, "edge_count matches exported open edges");
  assert.equal(edgeList.length, built.edges.length / 2 - blockedCount, "all blocked wall edges omitted");

  // BFS on exported edges must NOT cross x = 2.0 from left room to right room.
  const n = built.points.length / 3;
  const adj = Array.from({ length: n }, () => []);
  for (const e of edgeList) {
    adj[e.src].push(e.dst);
    adj[e.dst].push(e.src);
  }
  const leftNodes = [], rightNodes = [];
  for (let v = 0; v < n; v += 1) {
    if (built.points[v * 3] < 2.6) leftNodes.push(v);
    else if (built.points[v * 3] > 2.9) rightNodes.push(v);
  }
  assert.ok(leftNodes.length > 0 && rightNodes.length > 0);
  const seen = new Set([leftNodes[0]]);
  const q = [leftNodes[0]];
  while (q.length) {
    const u = q.shift();
    for (const w of adj[u]) if (!seen.has(w)) { seen.add(w); q.push(w); }
  }
  assert.ok(!rightNodes.some((v) => seen.has(v)), "exported graph must not traverse through solid wall");

  // Escalator vertex and incident edges must serialize kind = "escalator" (never undefined).
  assert.equal(raw.vertices[`Vertex_${escIdx}`].kind, "escalator");
  const escEdges = edgeList.filter((e) => e.src === escIdx || e.dst === escIdx);
  assert.ok(escEdges.length > 0, "escalator node should have open edges");
  for (const e of edgeList) {
    assert.equal(typeof e.kind, "string", "every exported edge keeps string kind");
    assert.ok(e.kind.length > 0);
  }
  assert.ok(escEdges.every((e) => e.kind === "escalator"), "edges incident to escalator carry kind=escalator");
});

// ------------------------------------------------------------------ Item 3: P710-04

test("P710-04: storedRunFromReplay populates finite result.inGrid for clipped bundled FDS replays", async () => {
  const replayPath = path.join(FE, "public", "examples", "replays", "duplex-apartment.fds-replay.json");
  const bytes = readFileSync(replayPath);
  const replay = await parseReplayBytes(bytes);
  const out = storedRunFromReplay(replay);
  assert.equal(out.info.clipped, true, "duplex replay is clipped");
  assert.ok(Number.isFinite(out.result.inGrid), "result.inGrid must be finite (not undefined/NaN)");
  assert.ok(out.result.inGrid > 0 && out.result.inGrid < out.result.n, `inGrid=${out.result.inGrid} within (0, ${out.result.n})`);
  const pct = Math.round((out.result.inGrid / Math.max(1, out.result.n)) * 100);
  assert.ok(Number.isFinite(pct) && pct > 0 && pct < 100, `rendered percentage ${pct}% must be valid`);

  // Legacy replay without explicit replay.box also yields finite inGrid.
  const legacy = { ...replay };
  delete legacy.box;
  const legacyOut = storedRunFromReplay(legacy);
  assert.ok(Number.isFinite(legacyOut.result.inGrid), "legacy replay without box still populates finite inGrid");
  assert.ok(legacyOut.result.inGrid >= 0 && legacyOut.result.inGrid <= legacyOut.result.n);
});

// ------------------------------------------------------------------ Item 4: P710-06

test("P710-06: PLAN_SETTINGS and RUN_SETTINGS include all active fire, suppression, FDS, and plan keys", () => {
  const src = readFileSync(path.join(FE, "src", "state", "useStudio.js"), "utf8");
  const parseList = (name) => {
    const m = src.match(new RegExp(`export const ${name} = \\[([\\s\\S]*?)\\];`));
    assert.ok(m, `${name} must remain a literal array export`);
    return [...m[1].matchAll(/"([^"]+)"/g)].map((x) => x[1]);
  };
  const runKeys = parseList("RUN_SETTINGS");
  const planKeys = parseList("PLAN_SETTINGS");
  const runSet = new Set(runKeys);
  const planSet = new Set(planKeys);

  for (const k of ["flamescapesSource", "flamescapesFdsBox"]) {
    assert.ok(runSet.has(k), `${k} must be in RUN_SETTINGS`);
  }
  const requiredInPlan = [
    ...runKeys,
    "sprinklers",
    "sprinklerSource",
    "sprinklerHazard",
    "sprinklerResponse",
    "sprinklerMode",
    "sprinklerOpenOn",
    "suppressionSystems",
    "systemsAgentOnly",
    "detectorEntryLag",
    "flamescapesOverhead",
    "flamescapesMeasures",
    "flamescapesSource",
    "flamescapesFdsBox",
    "perfBlockedExit",
    "perfDetection",
  ];
  for (const k of requiredInPlan) {
    assert.ok(planSet.has(k), `${k} must be in PLAN_SETTINGS`);
  }
});

// ------------------------------------------------------------------ Item 6: P5-02

test("P5-02: stacked upper doorway above a lower doorway in a 2-storey LOD1 wall stays open", () => {
  // Two-storey atrium (x=4..8, y=0..4, z=0..6) beside stacked rooms (x=0..4, z=0..3 and z=3..6),
  // with two doors stacked at the exact same plan position [4, 2] at z=0 and z=3.
  const model = {
    meta: { warnings: [] },
    levels: [
      { id: "L0", name: "Ground", ffl: 0, height: 3 },
      { id: "L1", name: "First", ffl: 3, height: 3 },
    ],
    rooms: [
      { id: "atrium", name: "Atrium", class: "Hall", level: "L0", ffl: 0, height: 6, area: 16, footprint: [[4, 0], [8, 0], [8, 4], [4, 4]], holes: [], walkable: true },
      { id: "r0", name: "Room 0", class: "Office", level: "L0", ffl: 0, height: 3, area: 16, footprint: [[0, 0], [4, 0], [4, 4], [0, 4]], holes: [], walkable: true },
      { id: "r1", name: "Room 1", class: "Office", level: "L1", ffl: 3, height: 3, area: 16, footprint: [[0, 0], [4, 0], [4, 4], [0, 4]], holes: [], walkable: true },
    ],
    doors: [
      { id: "d0", kind: "door", level: "L0", rooms: ["r0", "atrium"], position: [4, 2, 0], direction: [0, 1], width: 1.0 },
      { id: "d1", kind: "door", level: "L1", rooms: ["r1", "atrium"], position: [4, 2, 3], direction: [0, 1], width: 1.0 },
      { id: "exit0", kind: "exit", level: "L0", rooms: ["atrium", null], position: [8, 2, 0], direction: [0, 1], width: 1.0 },
    ],
    links: [],
  };
  const geo = lod1ToEgressGeometry(model);

  // Check wall mesh AABBs at the shared x=4 plane: none may overlap upper doorway y in (3.1, 5.0), z in (-2.4, -1.6).
  const overlapsUpper = [];
  for (const w of geo.walls) {
    let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity, z0 = Infinity, z1 = -Infinity;
    for (let i = 0; i < w.positions.length; i += 3) {
      x0 = Math.min(x0, w.positions[i]); x1 = Math.max(x1, w.positions[i]);
      y0 = Math.min(y0, w.positions[i + 1]); y1 = Math.max(y1, w.positions[i + 1]);
      z0 = Math.min(z0, w.positions[i + 2]); z1 = Math.max(z1, w.positions[i + 2]);
    }
    if (x0 < 4.05 && x1 > 3.95 && z0 < -1.6 && z1 > -2.4 && y0 < 5.0 && y1 > 3.1) {
      overlapsUpper.push({ x: [x0, x1], y: [y0, y1], z: [z0, z1] });
    }
  }
  assert.deepEqual(overlapsUpper, [], `solid wall box bricked over upper doorway: ${JSON.stringify(overlapsUpper)}`);

  // Voxelization with doors open (doors: []) and snapHoles: false must leave both doorway cells open (solid === 0).
  const { contentsFuel, ignitionFuel } = fuelsFor("A");
  const scene = buildScene({ ...geo, roofs: [], doors: [] }, { fire: [6, 0.5, -2], minCell: 0.25, maxCell: 0.25, upAxis: "y", snapHoles: false, contentsFuel, ignitionFuel });
  const g = scene.grid;
  const solidAt = (x, y, z) => {
    const i = Math.floor((x - g.origin[0]) / g.h);
    const j = Math.floor((y - g.origin[1]) / g.h);
    const k = Math.floor((z - g.origin[2]) / g.h);
    return scene.solid[i + g.nx * (j + g.ny * k)];
  };
  assert.equal(solidAt(4.0, 1.0, -2.0), 0, "lower doorway cell must be open");
  assert.equal(solidAt(4.0, 4.0, -2.0), 0, "upper doorway cell must be open (not bricked up)");
});

// ------------------------------------------------------------------ Item 7: P126-12

test("P126-12: NFPA 11 foam on Class B design-fire pool uses foam blanket control/extinguish times, not solid Evans decay", () => {
  const { contentsFuel, ignitionFuel, item } = fuelsFor("B");
  const df = designFireFor("B", "class");
  const grid = { nx: 8, ny: 6, nz: 8, h: 0.5, origin: [0, 0, 0], axes: [0, 1, 2] };
  const N = grid.nx * grid.ny * grid.nz;
  const solid = new Uint8Array(N);
  const fraction = new Float32Array(N * 4);
  const c0 = 4 + grid.nx * (0 + grid.ny * 4);
  const burnerSpec = itemBurner(grid, solid, c0, { alpha: df.alpha, growth: df.growth, item, fuel: ignitionFuel });
  const scene = { grid, solid, fraction, burner: burnerSpec, contents: { cells: [], masses: [] } };
  const sim = createSolver(scene, { contentsFuel, ignitionFuel });
  const roomCells = [];
  for (let c = 0; c < N; c += 1) roomCells.push(c);
  const sys = systemsRun(scene, sim, {
    rooms: [{ id: 1, name: "Generator Room", system: "foam", cells: roomCells, params: { releaseAt: 60, rate: FOAM.rate.value } }],
  });
  const times = foamTimes(FOAM.rate.value); // 6.5 L/(min m^2): control 9.6923 s, extinguish 29.5385 s
  const t0 = 60;
  const tCtrl = t0 + times.control;
  const tExt = t0 + times.extinguish;

  itemSuppression(sim, null, sys, t0);
  const b = sim.burner;
  assert.ok(Number.isFinite(b.stopAt) && Math.abs(b.stopAt - tExt) < 1e-6, `stopAt=${b.stopAt} should equal t0+extinguish=${tExt}`);

  // Before foam discharge: unattenuated design fire energy.
  const ePre = burnerHeat(b, t0 - 1, t0);
  assert.ok(ePre > 600e3, "pre-foam 1 s energy matches ~676 kW design pool");

  // Around control time (tCtrl): rate should be ~10% of pre-foam rate (blanketAt = 0.10 at tCtrl).
  const rateAtCtrl = burnerHeat(b, tCtrl, tCtrl + 0.01) / 0.01;
  const freeRateAtCtrl = (burnerHeat({ ...b, foam: null, stopAt: Infinity, suppression: null }, tCtrl, tCtrl + 0.01)) / 0.01;
  assert.ok(Math.abs(rateAtCtrl / freeRateAtCtrl - 0.1) < 0.005, `ratio at control time should be ~0.10, got ${(rateAtCtrl / freeRateAtCtrl).toFixed(4)}`);

  // At and after extinguishment time: strictly 0 J released.
  assert.equal(burnerHeat(b, tExt, tExt + 10), 0, "pool must be completely extinguished at t0 + extinguish");
  assert.equal(blanketAt(sys.rooms[0], tExt), 0);

  // itemResult reports foam suppression and stoppedAt.
  const res = itemResult(sim);
  assert.equal(res.suppressed, "foam");
  assert.equal(res.suppressedAt, t0);
  assert.ok(Math.abs(res.stoppedAt - tExt) < 1e-6);

  // Class K cooking oil in a foam room must NOT receive Class B foam blanketing or Class A water decay.
  const kFuels = fuelsFor("K");
  const kDf = designFireFor("K", "class");
  const kBurner = itemBurner(grid, solid, c0, { alpha: kDf.alpha, growth: kDf.growth, item: kFuels.item, fuel: kFuels.ignitionFuel });
  const kScene = { grid, solid, fraction, burner: kBurner, contents: { cells: [], masses: [] } };
  const kSim = createSolver(kScene, { contentsFuel: kFuels.contentsFuel, ignitionFuel: kFuels.ignitionFuel });
  const kSys = systemsRun(kScene, kSim, {
    rooms: [{ id: 1, name: "Fuel Room", system: "foam", cells: roomCells, params: { releaseAt: 10, rate: FOAM.rate.value } }],
  });
  itemSuppression(kSim, null, kSys, 10);
  assert.equal(kSim.burner.suppression ?? null, null, "Class K cooking oil must not get Class A Evans water decay");
  assert.equal(kSim.burner.foam ?? null, null, "Class K cooking oil must not get Class B NFPA 11 foam blanket");
});

// ------------------------------------------------------------------ Item 8: P8W-01 and P8W-03

test("P8W-01: summarise() enforces series coverage in okIndicative/okIndicativeW and verdict/verdictW", () => {
  const mkPairs = (dataset, nGood, nDrop) => {
    const out = [];
    for (let i = 0; i < nGood; i += 1) {
      out.push({ dataset, test: `t${i}`, cell: 0.27, quantity: "hglDepth", device: `d${i}`, model: 1.02 + (i % 3) * 0.02, measured: 1.0 + (i % 3) * 0.02 });
    }
    for (let i = 0; i < nDrop; i += 1) {
      out.push({ dataset, test: `drop${i}`, cell: 0.27, quantity: "hglDepth", device: `x${i}`, model: -1, measured: 1.0 });
    }
    return out;
  };
  const mkRun = (dataset, nGood, nDrop = 0) => ({
    id: `${dataset}/t0`,
    dataset,
    cell: 0.27,
    health: { ok: true },
    pairs: mkPairs(dataset, nGood, nDrop),
  });

  // Case A: 3 covered in-band datasets across 2+ labs + 4th dataset 50% dropped (covered = false) -> NOT calibrated!
  const runsA = [mkRun("steckler", 6, 0), mkRun("atf", 6, 0), mkRun("fsri", 6, 0), mkRun("nbs", 5, 5)];
  const sumA = summarise(runsA, S, { steckler: new Set(["hglDepth"]), atf: new Set(["hglDepth"]), fsri: new Set(["hglDepth"]), nbs: new Set(["hglDepth"]) });
  const qA = sumA.byQuantity.hglDepth[0.27];
  assert.equal(sumA.byDataset.nbs.hglDepth[0.27].covered, false);
  assert.ok(!qA.datasetsIndicativeOrBetter.includes("nbs"), "uncovered nbs must not be in datasetsIndicativeOrBetter");
  assert.equal(qA.claim, "indicative");
  assert.equal(qA.weighted.claim, "indicative");
  assert.equal(qA.final, "indicative");

  // Case B: 2 datasets BOTH 50% dropped (covered = false) -> NOT indicative!
  const runsB = [mkRun("atf", 5, 5), mkRun("fsri", 5, 5)];
  const sumB = summarise(runsB, S, { atf: new Set(["hglDepth"]), fsri: new Set(["hglDepth"]) });
  const qB = sumB.byQuantity.hglDepth[0.27];
  assert.equal(qB.datasetsIndicativeOrBetter.length, 0);
  assert.equal(qB.verdict, "not calibrated");
  assert.equal(qB.claim, "not calibrated");
  assert.equal(qB.weighted.verdict, "not calibrated");
  assert.equal(qB.weighted.claim, "not calibrated");
  assert.equal(qB.final, "not calibrated");
});

test("P8W-03: crossing.readQuantity and tenability-species.readValues require >= 3 in-band datasets from >= 2 independent labs", () => {
  const row = (dataset, model, measured) => ({
    dataset,
    status: "ok",
    represented: true,
    headCrossing60: { outcome: "pair", model, measured, measuredEarly: false, modelAtFirst: false },
  });

  // Case 1: 1 dataset from 1 lab (nistnrc) -> never calibrated (capped at indicative).
  const oneLab = [row("nistnrc", 100, 100), row("nistnrc", 110, 105), row("nistnrc", 95, 100)];
  const r1 = C.readQuantity(oneLab, "headCrossing60");
  assert.notEqual(r1.unweighted.word, "calibrated", "1 dataset / 1 lab must not be calibrated");
  assert.notEqual(r1.binWeighted.word, "calibrated");
  assert.notEqual(r1.seriesAlike.word, "calibrated");
  assert.equal(r1.unweighted.word, "indicative");

  // Case 2: 3 datasets ALL from the same lab (NBS/NIST: steckler, nbs, wtc) -> never calibrated!
  const sameLab3 = [
    row("steckler", 100, 100), row("steckler", 105, 100),
    row("nbs", 200, 195), row("nbs", 205, 200),
    row("wtc", 150, 150), row("wtc", 155, 150),
  ];
  const rSame = C.readQuantity(sameLab3, "headCrossing60");
  assert.equal(rSame.seriesInBand.length, 3);
  assert.equal(rSame.unweighted.word, "indicative", "3 datasets from 1 lab must be capped at indicative");
  assert.equal(rSame.binWeighted.word, "indicative");
  assert.equal(rSame.seriesAlike.word, "indicative");

  // Case 3: 2 in-band NIST + 1 out-of-band ATF -> never calibrated!
  const twoNistOneAtf = [
    row("nistnrc", 100, 100), row("nistnrc", 105, 100),
    row("wtc", 200, 195), row("wtc", 205, 200),
    row("atf", 300, 100), row("atf", 290, 100),
  ];
  const r2 = C.readQuantity(twoNistOneAtf, "headCrossing60");
  assert.notEqual(r2.unweighted.word, "calibrated");
  assert.notEqual(r2.binWeighted.word, "calibrated");

  // Case 4 (positive control): 3 in-band datasets across 2+ labs (nistnrc, atf, fsri) -> calibrated!
  const multiLab3 = [
    row("nistnrc", 100, 100), row("nistnrc", 105, 100),
    row("atf", 200, 195), row("atf", 205, 200),
    row("fsri", 150, 150), row("fsri", 155, 150),
  ];
  const r3 = C.readQuantity(multiLab3, "headCrossing60");
  assert.equal(r3.unweighted.word, "calibrated");
  assert.equal(r3.binWeighted.word, "calibrated");
  assert.equal(r3.seriesAlike.word, "calibrated");

  // Case 5: readTimes() with 1 lab also never calibrated.
  const rt = readTimes(oneLab.map((r) => ({ ...r, cell: 0.27 })), "headCrossing60", [{ id: "nistnrc/1", dataset: "nistnrc", cell: 0.27, health: { ok: true } }]);
  assert.notEqual(rt[0.27].strictest, "calibrated");

  // Case 6: readValues() seriesAlike with 3 datasets all from NBS/NIST must not say calibrated.
  const valRows = [
    { run: "steckler/1", dataset: "steckler", test: "1", cell: 0.27, device: "d1", model: 0.1, measured: 0.1 },
    { run: "steckler/1", dataset: "steckler", test: "1", cell: 0.27, device: "d2", model: 0.11, measured: 0.1 },
    { run: "nbs/1", dataset: "nbs", test: "1", cell: 0.27, device: "d1", model: 0.1, measured: 0.1 },
    { run: "nbs/1", dataset: "nbs", test: "1", cell: 0.27, device: "d2", model: 0.11, measured: 0.1 },
    { run: "wtc/1", dataset: "wtc", test: "1", cell: 0.27, device: "d1", model: 0.1, measured: 0.1 },
    { run: "wtc/1", dataset: "wtc", test: "1", cell: 0.27, device: "d2", model: 0.11, measured: 0.1 },
  ];
  const valRuns = [
    { id: "steckler/1", dataset: "steckler", cell: 0.27, health: { ok: true } },
    { id: "nbs/1", dataset: "nbs", cell: 0.27, health: { ok: true } },
    { id: "wtc/1", dataset: "wtc", cell: 0.27, health: { ok: true } },
  ];
  const rv = readValues(valRows, valRuns, 0.19);
  assert.equal(rv[0.27].seriesAlike.word, "indicative", "seriesAlike must enforce MIN_LABS >= 2");
});

// ------------------------------------------------------------------ Item 9: P710-08

test("P710-08: docs/methods-and-verification.md Lean section claims only modules present in axioms-all-2026-11-08.txt", () => {
  const doc = readFileSync(path.join(REPO, "docs", "methods-and-verification.md"), "utf8");
  const m = doc.match(/## What is proved in Lean 4([\s\S]*?)\n---/);
  assert.ok(m, "Lean 4 section found in docs/methods-and-verification.md");
  const section = m[1];

  // Parse the exact set of modules in formal/fireegress/axioms-all-2026-11-08.txt.
  const axText = readFileSync(path.join(REPO, "formal", "fireegress", "axioms-all-2026-11-08.txt"), "utf8");
  const axModules = new Set();
  for (const line of axText.split(/\r?\n/)) {
    const hit = line.match(/^'([^']+)'/);
    if (!hit) continue;
    const parts = hit[1].split(".");
    axModules.add(parts[0] === "FireEgress" ? parts[1] : parts[0]);
  }
  assert.equal(axModules.size, 16, "axioms-all-2026-11-08.txt lists 16 modules");

  // Must NOT claim all 41 modules or Physarum/Sixteen/Transport are covered by axioms-all-2026-11-08.txt.
  assert.ok(!/All theorems depend only on Lean's standard axioms[\s\S]*axioms-all-2026-11-08\.txt/.test(section) || /16 modules/.test(section),
    "must not claim all 41 modules are covered by axioms-all-2026-11-08.txt");
  assert.match(section, /16\s+modules/, "section must state the 16 modules in axioms-all-2026-11-08.txt");
  for (const mod of ["Physarum", "Sixteen", "Transport"]) {
    assert.ok(!axModules.has(mod));
  }
  // Every `.lean` module explicitly cited as covered by axioms-all-2026-11-08.txt in bullet list must be in axModules.
  const bulletText = section.split("\n").filter((l) => l.trim().startsWith("- ")).join("\n");
  const cited = [...bulletText.matchAll(/`([A-Za-z0-9]+)\.lean`/g)].map((x) => x[1]);
  assert.ok(cited.length >= 10, "bullet list should list key modules from axioms-all-2026-11-08.txt");
  for (const name of cited) {
    assert.ok(axModules.has(name), `cited module ${name}.lean is NOT in axioms-all-2026-11-08.txt`);
  }
});
