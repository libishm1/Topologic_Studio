/**
 * What a fire run burns and how it is read, on small rooms built here: the
 * first item in place of the contents under it, the smoke detectors in the
 * fire's own room, the sprinkler heads beside walls, their water once the
 * contents burn away, and the smoke the run lost.
 * node --test src/core/fireReadings.test.mjs
 */
import test from "node:test";
import assert from "node:assert/strict";
import { GAS, STAGES, createSolver, topology } from "./flamescapes.js";
import { buildScene, ceilingDetectors, runScene } from "./flamescapesRun.js";
import { designFireFor, fuelsFor } from "./fireClasses.js";
import { createSuppression, sprinklerSetup } from "./suppression.js";
import { STATE } from "./suppressionSystems.js";
import { performanceCheck } from "./performanceCheck.js";
import { smokeBudget, smokeDoubt, smokeLine } from "./smokeBudget.js";
import { describeFacts } from "./describeFacts.js";
import { summarizeResults } from "./workflowMode.js";

let id = 0;
const box = (x0, y0, z0, x1, y1, z1) => ({
  itemId: (id += 1),
  positions: Float32Array.from([x0, y0, z0, x1, y0, z0, x1, y1, z0, x0, y1, z0, x0, y0, z1, x1, y0, z1, x1, y1, z1, x0, y1, z1]),
  indices: Uint32Array.from([0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4, 2, 3, 7, 2, 7, 6, 1, 2, 6, 1, 6, 5, 0, 4, 7, 0, 7, 3]),
});
/** Two rooms w and w2 m long, d m deep and h high in a row along x, a 1 m door between them (its head 2.1 m up) and one out of the second. */
function rooms({ w = 4, w2 = 6, d = 4, h = 2.6, roof = true } = {}) {
  const x = w + 0.2, X = x + w2;
  const leaf = (at) => ({ ...box(at + 0.08, 0, 1.5, at + 0.12, 2.1, 2.5), kind: "leaf" });
  return {
    floors: [box(-0.2, -0.3, -0.2, X + 0.2, 0, d + 0.2)],
    roofs: roof ? [box(-0.2, h, -0.2, X + 0.2, h + 0.3, d + 0.2)] : [],
    walls: [
      box(-0.2, 0, -0.2, X + 0.2, h, 0), box(-0.2, 0, d, X + 0.2, h, d + 0.2), box(-0.2, 0, 0, 0, h, d),
      ...[w, X].flatMap((a) => [box(a, 0, 0, a + 0.2, h, 1.5), box(a, 0, 2.5, a + 0.2, h, d), box(a, 2.1, 1.5, a + 0.2, h, 2.5)]),
    ],
    openings: [leaf(w), leaf(X)],
  };
}
/** A scene set up as the app sets it up. */
function appScene(geometry, fire, { cls = "A", growth = "class", ...more } = {}) {
  const { contentsFuel, ignitionFuel, item } = fuelsFor(cls);
  return buildScene(geometry, { fire, contentsFuel, ignitionFuel, item, designFire: designFireFor(cls, growth), setup: "app", snapOpenings: false, minCell: 0.34, maxCell: 0.35, ...more });
}
const ijk = (g, c) => [c % g.nx, Math.floor(c / g.nx) % g.ny, Math.floor(c / (g.nx * g.ny))];
const centre = (g, c) => ijk(g, c).map((q, d) => g.origin[d] + (q + 0.5) * g.h);
const solverOf = (scene, options = {}) => createSolver(scene, { contentsFuel: scene.fuels.contentsFuel, ignitionFuel: scene.fuels.ignitionFuel, seed: 1, ...options });
const stage = (name) => STAGES.find(([n]) => n === name)[1];

test("the smoke detectors stand in the fire's own room, never past its open door", () => {
  for (const fire of [[2, 0.75, 2], [3.2, 0.75, 2], [1, 0.75, 1.2], [5.2, 0.75, 2]]) {
    const scene = appScene(rooms(), fire), D = ceilingDetectors(scene), g = scene.grid;
    assert.ok(D.cells.length > 0);
    for (const c of D.cells) {
      const [x, y, z] = centre(g, c);
      assert.ok(fire[0] < 4 ? x < 4.1 : x > 4.1 && x < 10.4, `a detector at ${x.toFixed(1)} m for a fire at ${fire[0]} m`);
      assert.ok(z > 0 && z < 4 && y > 1.8 && y < 2.6);
    }
  }
});

test("no detector stands in the grid's outer layer, which the solver holds at clean outside air", () => {
  const hall = { floors: [box(-15, -0.3, -10, 15, 0, 10)], roofs: [box(-15, 3, -10, 15, 3.3, 10)], walls: [box(-15, 0, -10, 15, 3, -9.8), box(-15, 0, 9.8, 15, 3, 10)] };
  const scene = appScene(hall, [0, 0.75, 0], { maxCells: 9000 }), D = ceilingDetectors(scene), g = scene.grid;
  assert.ok(scene.clipped && D.cells.length > 0);
  for (const c of D.cells) {
    const [i, j, k] = ijk(g, c);
    assert.ok(i > 0 && k > 0 && i < g.nx - 1 && k < g.nz - 1 && j < g.ny - 1);
  }
});

test("with no ceiling over the fire no detector is made up, and a published run's set-up is as it was", () => {
  assert.equal(ceilingDetectors(appScene(rooms({ roof: false }), [2, 0.75, 2])).cells.length, 0);
  const { contentsFuel, ignitionFuel, item } = fuelsFor("A");
  const locked = buildScene(rooms(), { fire: [2, 0.75, 2], contentsFuel, ignitionFuel, item, designFire: designFireFor("A", "class"), minCell: 0.34, maxCell: 0.35 });
  for (const key of ["sight", "roomSight", "wetBelow"]) assert.equal(locked[key], undefined);
  assert.ok(ceilingDetectors(locked).cells.length > 0);
});

test("under a door's head the ceiling is the room's beside it, so no detector hangs in the plume", () => {
  for (const x of [3.9, 4.05, 4.2, 4.35]) {
    const scene = appScene(rooms({ h: 3.4 }), [x, 0.75, 2]), D = ceilingDetectors(scene), g = scene.grid;
    assert.ok(D.cells.length > 0 && D.distance.every((d) => d > 1.5), `a fire at ${x} m, detectors at ${D.distance} m`);
    assert.ok([...D.cells].every((c) => centre(g, c)[1] > 2.6), "under the ceiling, not under the door's head");
    assert.equal(new Set([...D.cells].map((c) => centre(g, c)[0] < 4.1)).size, 1, "in one room");
    assert.equal(ceilingDetectors(appScene(rooms({ h: 3.4, roof: false }), [x, 0.75, 2])).cells.length, 0, "a door's head is no ceiling");
  }
});

test("the first item stands in the lowest open row, with none of the contents in its columns", () => {
  const scene = appScene(rooms(), [2, 0.75, 2]), { grid: g, solid, contents, burner, ignition } = scene;
  assert.equal(solid[ignition.cell - g.nx], 1, "it stands on its floor");
  const base = g.origin[1] + ijk(g, ignition.cell)[1] * g.h;
  assert.ok(Math.abs(base) <= g.h / 2 + 1e-9, `its base is ${base.toFixed(2)} m over the floor`);
  const columns = new Set(burner.layers[0].map((c) => `${ijk(g, c)[0]},${ijk(g, c)[2]}`));
  assert.deepEqual(contents.cells.filter((c) => columns.has(`${ijk(g, c)[0]},${ijk(g, c)[2]}`)), []);
});

test("a metal, a battery or an item left to the solver burns its own mass, not the contents' with it", () => {
  for (const [cls, growth] of [["D", "class"], ["L", "class"], ["B", "solver"]]) {
    const scene = appScene(rooms(), [2, 0.75, 2], { cls, growth }), sim = solverOf(scene), c = scene.ignition.cell, { item } = fuelsFor(cls);
    assert.equal(sim.fuelKind[c], 1);
    assert.ok(Math.abs(sim.fuelMass[c] - item.mass) < 1e-6, `class ${cls}: ${sim.fuelMass[c]} kg for an item of ${item.mass} kg`);
    assert.equal(sim.fuelMass[c + scene.grid.nx], 0, "nothing floats over it");
    assert.ok(scene.contents.cells.length > 50, "the rest of the contents stay");
  }
});

const head = (x, y, z) => ({ id: 1, position: [x, y, z], footprint: { centre: [x, z], axis: [1, 0], half: [1.6, 1.6] }, coverage: 10, flowLpm: 60, activationC: 68, rti: 50, c: 0.7 });

test("a sprinkler head beside a wall reads the gas on its own side of it", () => {
  const scene = appScene(rooms(), [2, 0.75, 2]), g = scene.grid;
  let beside = 0;
  for (const off of [0.05, 0.1, 0.15, 0.2, 0.3]) {
    for (const [x, z] of [[off, 2], [4 - off, 3.2], [2, off], [2, 4 - off], [off, off], [4 - off, 4 - off], [4.2 + off, 3.2]]) {
      const [h] = sprinklerSetup(scene, [head(x, 2.45, z)]).heads;
      assert.ok(h.sensor >= 0, `no gas for a head at ${x.toFixed(2)}, ${z.toFixed(2)}`);
      assert.ok(!scene.solid[h.sensor] && h.columns.length > 0 && !h.inWall);
      const at = centre(g, h.sensor);
      assert.equal(at[0] < 4.1, x < 4.1, "read through the wall");
      if (Math.floor((x - g.origin[0]) / g.h) !== ijk(g, h.sensor)[0] || Math.floor((z - g.origin[2]) / g.h) !== ijk(g, h.sensor)[2]) beside += 1;
    }
  }
  assert.ok(beside > 0, "some of them stand in a wall's column");
});

test("a head really inside a wall says so, and one over the grid is outside it", () => {
  // A wall 1.4 m thick, so that no open cell is near its middle; a grid that ends over the rooms.
  const geometry = rooms();
  geometry.walls.push(box(6.5, 0, 0, 7.9, 2.6, 4));
  const scene = appScene(geometry, [2, 0.75, 2]);
  const { heads } = sprinklerSetup(scene, [head(7.2, 2.45, 2), head(2, 30, 2), head(60, 2.45, 2)]);
  assert.deepEqual(heads.map((h) => [h.sensor, Boolean(h.inWall)]), [[-1, true], [-1, false], [-1, false]]);
});

/** One step of water on a column whose upper contents have burnt away: what the cell under them took. */
function waterOn(scene, by) {
  const sim = solverOf(scene), { nx } = sim.grid;
  const low = scene.contents.cells.find((c) => sim.fuelMass[c] > 0 && sim.fuelMass[c + nx] > 0 && sim.fuelMass[c + 2 * nx] === 0);
  const top = low + nx;
  sim.fuelMass[top] = 0;
  sim.kind[top] = GAS;
  sim.kindVersion += 1;
  topology(sim);
  const before = sim.moisture[low];
  if (by === "spray") {
    sim.suppression = createSuppression(sim.N, { mode: "wetting" });
    sim.suppression.columns.push({ top: top + 4 * nx, count: 4, flux: 0.02 });
    stage("spray")(sim, 0.1);
    const { emitted, evaporated, wetted, floor } = sim.suppression.stats;
    assert.ok(Math.abs(emitted - evaporated - wetted - floor) < 1e-12, "the water balances");
    assert.ok(Math.abs(emitted - 0.002) < 1e-12);
  } else {
    const state = new Float32Array(2 * STATE.stride);
    state[STATE.stride + STATE.wet] = 0.5;
    sim.systems = { state, wet: Uint32Array.of(top), wetRoom: Uint16Array.of(1), wetFlux: Float32Array.of(0.02), rooms: [{ stats: { wetted: 0 } }] };
    stage("foamWet")(sim, 0.1);
  }
  return sim.moisture[low] - before;
}

test("sprinkler and foam water wets the fuel left under contents that have burnt away", () => {
  const scene = appScene(rooms(), [2, 0.75, 2]);
  assert.ok(waterOn(scene, "spray") > 0.0009);
  assert.ok(waterOn(scene, "foam") > 0.0009);
  // A published run keeps the water it had: down to the floor past that fuel.
  const { contentsFuel, ignitionFuel, item } = fuelsFor("A");
  const locked = buildScene(rooms(), { fire: [2, 0.75, 2], contentsFuel, ignitionFuel, item, minCell: 0.34, maxCell: 0.35 });
  assert.equal(waterOn(locked, "spray"), 0);
  assert.equal(waterOn(locked, "foam"), 0);
});

const run = (scene, options = {}) => runScene(scene, { nodes: Float32Array.from([2, 0.75, 2]), horizon: 12, frameSeconds: 4, particles: 0, ...options });

test("a run says how much of the smoke it made is lost: most of a battery's, none where mass is conserved", () => {
  const scene = appScene(rooms({ w2: 3 }), [2, 0.75, 2], { cls: "L", minCell: 0.4, maxCell: 0.41 });
  const { smoke, stats } = run(scene);
  assert.ok(smoke.made > 0.02 && smoke.made === stats.sootReleased);
  assert.ok(smoke.lost > 0.3 && smoke.lost < 1, `lost ${smoke.lost}`);
  assert.ok(Math.abs(smoke.gas + smoke.walls + smoke.left - smoke.made * (1 - smoke.lost)) < 1e-9 * smoke.made);
  assert.match(smokeLine(smoke), /^Smoke counted: \d+ % of what the fire made\./);
  assert.ok(run(scene, { solverOptions: { conserveMass: 1 } }).smoke.lost < 0.01);
});

test("a run that kept its smoke says nothing, and one that made none has no budget", () => {
  assert.equal(smokeBudget({ made: 0, gas: 0, walls: 0, left: 0 }), null);
  // Five milligrams lost darken nothing, so they take no pass away.
  assert.equal(smokeBudget({ made: 5e-6, gas: 1e-6, walls: 0, left: 0 }), null);
  assert.equal(smokeBudget({ made: 0.1, gas: NaN, walls: 0, left: 0 }), null);
  const kept = smokeBudget({ made: 0.1, gas: 0.09, walls: 0.004, left: 0.002 });
  assert.ok(Math.abs(kept.lost - 0.04) < 1e-12);
  assert.equal(smokeLine(kept), null);
  assert.equal(smokeDoubt(kept), null);
  assert.equal(smokeDoubt(null), null);
  // More in the gas than was made (gas that cools takes in more of its own) is no loss.
  assert.equal(smokeBudget({ made: 0.1, gas: 0.11, walls: 0, left: 0 }).lost, 0);
  assert.equal(smokeLine(smokeBudget({ made: 0.12, gas: 0.04, walls: 0.001, left: 0 })), "Smoke counted: 34 % of what the fire made. The rest was lost in the calculation, so visibility reads better than it should, and toxic gas lower.");
});

test("no storey passes the performance check on a run that lost its smoke, and a failing one still fails", () => {
  const graph = { nodes: Float32Array.from([0, 0.75, 0, 1, 0.75, 0, 2, 0.75, 0]), edges: Uint32Array.from([0, 1, 1, 2]), kinds: new Uint8Array(3), upAxis: "y", agentHeight: 0.75, spacing: 1 };
  const opts = { levels: [0], exits: [0], horizon: 600, step: 1, detection: 30, alarm: 0, pre1: 30, pre99: 120, measured: { scale: 60, shape: 1.5, label: "measured" } };
  const safe = Float64Array.from([400, 300, 200]), late = Float64Array.from([400, 300, 100]);
  const doubt = smokeDoubt(smokeBudget({ made: 0.12, gas: 0.04, walls: 0, left: 0 }));
  assert.equal(performanceCheck(graph, safe, opts).status, "pass");
  const told = performanceCheck(graph, safe, { ...opts, doubt });
  assert.equal(told.status, "cannot tell");
  assert.equal(told.storeys[0].measured.status, "cannot tell");
  assert.match(told.storeys[0].text, /the fire run lost 67 % of the smoke it made/);
  const fails = performanceCheck(graph, late, { ...opts, doubt });
  assert.equal(fails.status, "fail");
  assert.doesNotMatch(fails.storeys[0].text, /lost/);
});

test("the description and the summary of the results say how much of the smoke a run lost", () => {
  const smoke = smokeBudget({ made: 0.12, gas: 0.04, walls: 0, left: 0 }), combustion = { time: 60, horizon: 60, peak: 200, cell: 0.34, smokeSummary: smoke };
  const perf = { status: "cannot tell", start: 60, factor: 1, detection: 30, cue: 30, detectionFrom: "ceiling", storeys: [{ status: "cannot tell" }], doubt: smokeDoubt(smoke) };
  const facts = (s) => describeFacts(s).text, said = facts({ combustion, perf });
  assert.match(said, /Smoke counted: 33 % of what the fire made/);
  assert.match(said, /Performance check .*storeys: 1 cannot tell; the fire run lost 67 % of the smoke/);
  const kept = { ...combustion, smokeSummary: smokeBudget({ made: 0.1, gas: 0.099, walls: 0, left: 0 }) };
  assert.doesNotMatch(facts({ combustion: kept, perf: { ...perf, doubt: null } }), /Smoke counted|lost/);
  assert.match(summarizeResults({ combustionInfo: combustion }).smokeNote, /67 % of the smoke/);
  assert.equal(summarizeResults({ combustionInfo: kept }).smokeNote, null);
});
