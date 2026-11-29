/**
 * Item 13 of the fire calibration plan (16.11, 16.12, 16.23): a timber
 * lining that heats, pyrolyses, ignites and adds its fuel (timberLinings,
 * off by default; CPU only). A small case of tools/timber-lining-check.mjs
 * (b)1, its box with one timber wall; that tool holds the full checks. And
 * plan 16.11 point 13: the GPU does not run a scene with a timber face (its
 * kernels would treat the timber as inert), so the run falls back to the CPU.
 */
import test from "node:test";
import assert from "node:assert/strict";
import { DEFAULTS, GAS, INERT, NS, SPECIES, TIMBER_SOUTHERN_PINE, Y_O2_AIR, createSolver, gasDensity, step, timberLayer, walls } from "./flamescapes.js";
import { supported } from "./flamescapesGpu.js";
import { MATERIAL, MATERIALS } from "./voxelize.js";

const PINE = TIMBER_SOUTHERN_PINE;
const TA = DEFAULTS.ambient;
const TP = PINE.timber.ignition;
const KRC = PINE.k * PINE.rho * PINE.c;
const INERT_FUEL = { heatOfCombustion: 17.5e6, yields: { co2: 1.27, co: 0.004, soot: 0.015 }, embers: false, ignitionTemperature: 300 };
const GYPSUM = { thickness: 0.0127, k: 0.48, rho: 1440, c: 840 };

/** An inert material of `layers` (the tool's material()). */
function material(layers, name = "timber") {
  const t = layers.reduce((a, l) => a + l.thickness, 0);
  const areal = layers.reduce((a, l) => a + l.rho * l.thickness, 0);
  return { name, rho: areal / t, c: layers.reduce((a, l) => a + l.rho * l.c * l.thickness, 0) / areal, k: layers[0].k, eps: PINE.eps, layers };
}

/** The tool's box: 4 x 4 x 4 inner cells in stone, one wall one cell thick at x-low of `mat` (slot 3), the gas air at gasT. */
function buildBox(mat, options = {}, gasT = 600) {
  const nx = 6, ny = 6, nz = 6, N = nx * ny * nz, M = MATERIALS;
  const grid = { nx, ny, nz, h: 0.2, origin: [0, 0, 0], axes: [0, 1, 2], upAxis: "y", cells: N };
  const fraction = new Float32Array(N * M);
  const solid = new Uint8Array(N);
  for (let c = 0; c < N; c += 1) {
    const i = c % nx, j = Math.floor(c / nx) % ny, k = Math.floor(c / (nx * ny));
    const inner = j > 0 && j < ny - 1 && k > 0 && k < nz - 1;
    if (i === 0 && inner) {
      solid[c] = 1;
      fraction[c * M + MATERIAL.WOOD] = 1;
    } else if (i === 0 || i === nx - 1 || !inner) {
      solid[c] = 1;
      fraction[c * M] = 1;
    }
  }
  const scene = { grid, fraction, solid, contents: { cells: [], masses: [] }, ignition: null, pilot: null };
  const sim = createSolver(scene, { contentsFuel: INERT_FUEL, ignitionFuel: INERT_FUEL, seed: 1, inert: [INERT[0], INERT[1], INERT[2], mat], wallConvection: 0, emitAbove: 1e9, ...options });
  for (let c = 0; c < sim.N; c += 1) {
    if (sim.kind[c] !== GAS) continue;
    sim.T[c] = gasT;
    for (let s = 0; s < NS; s += 1) sim.Y[c * NS + s] = 0;
    sim.Y[c * NS + SPECIES.O2] = Y_O2_AIR;
    sim.rho[c] = gasDensity(gasT, sim.Y, c * NS);
  }
  return sim;
}

/** q dt / C into the room-facing node of every wall (the tool's heatFaces for direction +x), then the walls stage alone. */
function heatAndWalls(sim, dt, q) {
  const W = sim.wall, n = W.n;
  for (let w = 0; w < W.cells.length; w += 1) {
    const s = W.meta[w] >> 2;
    const node = n - 1; // the room's face: axis x, direction +x
    W.T[w * n + node] += (q * dt) / W.C[s * n + node];
  }
  walls(sim, dt);
  sim.time += dt;
  sim.steps += 1;
}

const FIELDS = ["T", "Ts", "Y", "u", "v", "w", "rho", "p", "fuelMass"];

test("item 13 is off by default, and set to 0 a box with a timber wall runs as the default bit for bit", () => {
  assert.equal(DEFAULTS.timberLinings, 0);
  const mat = material([timberLayer(0.018)]);
  const a = buildBox(mat);
  const b = buildBox(mat, { timberLinings: 0 });
  assert.equal(a.wall.timber, undefined);
  for (let s = 0; s < 20; s += 1) {
    step(a, 0.1);
    step(b, 0.1);
  }
  for (const k of FIELDS) assert.deepEqual(b[k], a[k], k);
  assert.deepEqual(b.wall.T, a.wall.T);
  assert.deepEqual(b.stats, a.stats);
  for (const k of ["timberPyrolysed", "timberOut", "timberEndotherm", "timberReleased", "timberFaces"]) assert.equal(k in a.stats, false, k);
});

test("item 13: an 18 mm pine lining under 30 kW/m^2 ignites at the closed-form time and its vapour enters the gas", () => {
  const dt = 0.1, q = 30e3;
  const exact = (Math.PI / 4) * KRC * ((TP - TA) / q) ** 2; // the no-loss time to ignition
  const on = buildBox(material([timberLayer(0.018)]), { timberLinings: 1 });
  const off = buildBox(material([timberLayer(0.018)]));
  const TB = on.wall.timber;
  assert.ok(TB && TB.faces === 32, "two timber ends a wall: the room's face (+x) and the back (the grid's side)");
  const until = Math.round((exact + 20) / dt);
  for (let s = 0; s < until; s += 1) {
    heatAndWalls(on, dt, q);
    heatAndWalls(off, dt, q);
  }
  const room = Array.from({ length: TB.faces }, (_, f) => f).filter((f) => TB.dir[f] === 0); // the faces towards +x, as the tool's faceOf(sim, w, 0)
  assert.equal(room.length, 16);
  const tig = room.map((f) => TB.charAt[f]);
  assert.ok(tig.every((t) => t === tig[0]), "every face the same");
  assert.ok(Math.abs(tig[0] - exact) <= 0.05 * exact + dt, `t_ig ${tig[0]} s against (pi/4) k rho c dT^2 / q^2 = ${exact} s`);
  assert.ok(on.stats.timberFaces === 16 && on.stats.timberPyrolysed > 0, `pyrolysed ${on.stats.timberPyrolysed} kg`);
  let vapour = 0, offVapour = 0;
  for (let c = 0; c < on.N; c += 1) if (on.kind[c] === GAS) {
    vapour += on.Y[c * NS + SPECIES.FUEL] * on.rho[c] * on.V;
    offVapour += off.Y[c * NS + SPECIES.FUEL] * off.rho[c] * off.V;
  }
  assert.ok(vapour > 0, `the gas holds ${vapour} kg of the timber's vapour`);
  // The item off: the same wall is inert; nothing pyrolyses and no vapour enters the gas.
  assert.equal(offVapour, 0);
  assert.equal("timberPyrolysed" in off.stats, false);
});

test("item 13 is CPU only: the GPU does not take a scene with a timber face while the item is on (plan 16.11 point 13)", () => {
  const timber = material([timberLayer(0.018)]);
  assert.equal(supported(buildBox(timber, { timberLinings: 1 })), false, "item on, a timber face: the CPU runs it");
  assert.equal(supported(buildBox(timber)), true, "item off: the timber is the inert lining the GPU has always run");
  assert.equal(supported(buildBox(material([GYPSUM], "gypsum"), { timberLinings: 1 })), true, "item on, no timber face: the GPU runs it");
});
