/**
 * Item 8 of the fire calibration plan (16.43, second attempt; 16.44): the
 * gas's CO2 and H2O radiate by the rank correlated spectral line weighted sum
 * of gray gases (gasRadiation, off by default, CPU only). Small cases taken
 * from tools/gas-radiation-check.mjs (c), (f) and (i); that tool holds the
 * full checks.
 */
import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { DEFAULTS, GAS, MOLAR, NS, SOLID, SPECIES, createSolver, gasDensity, radiationStage, step } from "./flamescapes.js";
import { gasTableLoads, gasTablesFrom } from "./gasRadiation.js";
import { MATERIALS } from "./voxelize.js";

const DT = 0.05;
const TABLES = fileURLToPath(new URL("../../public/gas-radiation/gas-radiation-tables.f32", import.meta.url));
const INERT_FUEL = { heatOfCombustion: 17.5e6, yields: { co2: 1.27, co: 0.004, soot: 0.015 }, embers: false, ignitionTemperature: 300 };

/** A closed box of n^3 open cells (y up) in stone walls one cell thick. */
function boxScene(n, h) {
  const nx = n + 2, N = nx ** 3;
  const grid = { nx, ny: nx, nz: nx, h, origin: [0, 0, 0], axes: [0, 1, 2], upAxis: "y", cells: N };
  const fraction = new Float32Array(N * MATERIALS);
  const solid = new Uint8Array(N);
  for (let c = 0; c < N; c += 1) {
    const i = c % nx, j = Math.floor(c / nx) % nx, k = Math.floor(c / (nx * nx));
    if (i === 0 || j === 0 || k === 0 || i === nx - 1 || j === nx - 1 || k === nx - 1) {
      solid[c] = 1;
      fraction[c * MATERIALS] = 1;
    }
  }
  return { grid, fraction, solid, contents: { cells: [], masses: [] }, ignition: null, pilot: null };
}

/** Mass fractions for mole fractions xc of CO2 and xw of H2O in air, no soot. */
function mixture(xc, xw) {
  const MN2 = 0.028, airO2 = 0.232 / 0.032 / (0.232 / 0.032 + 0.768 / MN2);
  const rest = 1 - xc - xw, xo = rest * airO2, xn = rest - xo;
  const m = xc * MOLAR[SPECIES.CO2] + xw * MOLAR[SPECIES.H2O] + xo * MOLAR[SPECIES.O2] + xn * MN2;
  const Y = new Float64Array(NS);
  Y[SPECIES.CO2] = (xc * MOLAR[SPECIES.CO2]) / m;
  Y[SPECIES.H2O] = (xw * MOLAR[SPECIES.H2O]) / m;
  Y[SPECIES.O2] = (xo * MOLAR[SPECIES.O2]) / m;
  return Y;
}

/** A 1 m box of 0.25 m cells whose gas is soot-free CO2 and H2O at T; its walls stay at ambient. */
function hotBox(options, T = 1000) {
  const sim = createSolver(boxScene(4, 0.25), { contentsFuel: INERT_FUEL, ignitionFuel: INERT_FUEL, seed: 1, dt: DT, ...options });
  const Y = mixture(0.1, 0.2);
  for (let c = 0; c < sim.N; c += 1) {
    if (sim.kind[c] !== GAS) continue;
    for (let s = 0; s < NS; s += 1) sim.Y[c * NS + s] = Y[s];
    sim.T[c] = T;
    sim.rho[c] = gasDensity(T, sim.Y, c * NS);
  }
  return sim;
}

const fields = (sim) => [sim.T, sim.Ts, sim.Y, sim.u, sim.v, sim.w, sim.rho, sim.p];
const solidsWarmed = (sim) => {
  let n = 0;
  for (let c = 0; c < sim.N; c += 1) if (sim.kind[c] === SOLID && sim.Ts[c] > DEFAULTS.ambient) n += 1;
  return n;
};

test("item 8 is off by default; set to 0 a run is the default's bit for bit, and no table is read", () => {
  assert.equal(DEFAULTS.gasRadiation, 0);
  const loads = gasTableLoads.count;
  const a = hotBox({ surfaceRayStart: 1 });
  const b = hotBox({ surfaceRayStart: 1, gasRadiation: 0 });
  for (let s = 0; s < 4; s += 1) {
    step(a, DT);
    step(b, DT);
  }
  const fa = fields(a), fb = fields(b);
  for (let q = 0; q < fa.length; q += 1) assert.deepEqual(fb[q], fa[q], `field ${q}`);
  assert.deepEqual(b.stats, a.stats);
  for (const k of ["radFloor", "gasRays", "gasEmitters", "radShareNegative"]) assert.equal(k in a.stats, false, k);
  assert.equal(a.gasModel, null);
  assert.equal(gasTableLoads.count, loads, "the tables' reader is not called with the item off");
});

test("item 8 on: the solver refuses to start without surfaceRayStart or without the tables", () => {
  const M = gasTablesFrom(readFileSync(TABLES));
  assert.throws(() => hotBox({ gasRadiation: 1, gasTables: M }), /surfaceRayStart/);
  assert.throws(() => hotBox({ gasRadiation: 1, surfaceRayStart: 1 }), /tables/);
});

test("item 8 on: a soot-free hot gas radiates to the walls, and each step's emission is accounted for", () => {
  const M = gasTablesFrom(readFileSync(TABLES));
  const off = hotBox({ surfaceRayStart: 1 });
  const on = hotBox({ surfaceRayStart: 1, gasRadiation: 1, gasTables: M });
  const gasHeat = (sim) => {
    let e = 0;
    for (let c = 0; c < sim.N; c += 1) if (sim.kind[c] === GAS) e += sim.rho[c] * sim.T[c];
    return e;
  };
  const before = gasHeat(on);
  // Off: with no soot the gas emits nothing, so the stage leaves the gas and the walls as they were.
  const T0 = off.T.slice(), Ts0 = off.Ts.slice();
  radiationStage(off, DT);
  assert.deepEqual(off.T, T0);
  assert.deepEqual(off.Ts, Ts0);
  // On: the gas emits in its bands, cools, and the walls take the heat.
  let emitted = 0;
  for (let s = 0; s < 3; s += 1) {
    radiationStage(on, DT);
    const w = on.work;
    const gas = w.bandGas.reduce((x, y) => x + y, 0);
    let solid = w.bandSolid.reduce((x, y) => x + y, 0);
    if (on.wall && w.bandWallLo) for (let q = 0; q < on.wall.cells.length; q += 1) solid += w.bandWallLo[q] + w.bandWallHi[q];
    const emit = w.bandEmit[0] + w.bandEmit[1];
    assert.ok(w.bandEmit[0] > 0, "the gas emits");
    assert.ok(Math.abs(emit - (gas + solid + w.bandOut[0])) <= 1e-9 * emit, `step ${s}: emitted ${emit} J, taken ${gas + solid + w.bandOut[0]} J`);
    emitted += w.bandEmit[0];
  }
  assert.ok(gasHeat(on) < before, "the gas cools");
  assert.ok(solidsWarmed(on) > 0, "the walls warm");
  assert.ok(on.stats.gasEmitters > 0 && on.stats.gasRays === 8 * on.stats.gasEmitters, `rays ${on.stats.gasRays}, emitters ${on.stats.gasEmitters}`);
  assert.ok(emitted > 0);
});
