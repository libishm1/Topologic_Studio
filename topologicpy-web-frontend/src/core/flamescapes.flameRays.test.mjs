/**
 * Items 12 and 14 of the fire calibration plan (16.10, 16.14): the burner's
 * radiant part leaves from its flame (burnerFlameRays) and a flame radiates
 * its radiant fraction once (flameRadiantOnce). Both off by default. Small
 * cases taken from tools/burner-rays-check.mjs (a), (h) and
 * tools/flame-radiant-once-check.mjs (a); those tools hold the full checks.
 */
import test from "node:test";
import assert from "node:assert/strict";
import { DEFAULTS, GAS, METHANE, NS, SPECIES, burnerStep, createSolver, gasDensity, mixtureCp, radiationStage, skinMass, step } from "./flamescapes.js";
import { MATERIALS } from "./voxelize.js";

const DT = 0.1;
const INERT_FUEL = { heatOfCombustion: 17.5e6, yields: { co2: 1.27, co: 0.004, soot: 0.015 }, embers: false, ignitionTemperature: 300 };
const SOOTY = { heatOfCombustion: METHANE.heatOfCombustion, yields: { co2: METHANE.yields.co2, co: 0, soot: 0.1 } };

/** A box of n inner cells, y up, in stone walls two cells thick (the check tools' box). */
function box([ni, nj, nk]) {
  const nx = ni + 4, ny = nj + 4, nz = nk + 4;
  const at = (i, j, k) => i + nx * (j + ny * k);
  const inner = (i, j, k) => i >= 2 && i < ni + 2 && j >= 2 && j < nj + 2 && k >= 2 && k < nk + 2;
  const wallOf = (i, j, k) => (i < 2 ? 0 : i >= ni + 2 ? 1 : j < 2 ? 2 : j >= nj + 2 ? 3 : k < 2 ? 4 : 5);
  return { nx, ny, nz, N: nx * ny * nz, inner, wallOf, cell: (i, j, k) => at(i + 2, j + 2, k + 2) };
}
const coords = (g, c) => [c % g.nx, Math.floor(c / g.nx) % g.ny, Math.floor(c / (g.nx * g.ny))];

function buildSim(g, h, { layers, fuel = METHANE, chi = 0.3, rays = 16, q = 1e5, options = {} }) {
  const M = MATERIALS;
  const grid = { nx: g.nx, ny: g.ny, nz: g.nz, h, origin: [0, 0, 0], axes: [0, 1, 2], upAxis: "y", cells: g.N };
  const fraction = new Float32Array(g.N * M);
  const solid = new Uint8Array(g.N);
  for (let c = 0; c < g.N; c += 1) {
    const [i, j, k] = coords(g, c);
    if (!g.inner(i, j, k)) {
      solid[c] = 1;
      fraction[c * M] = 1;
    }
  }
  const burner = { layers: layers.map((l) => l.map(([i, j, k]) => g.cell(i, j, k))), hrr: [[0, q]], radiantFraction: chi, rays, fuel };
  const scene = { grid, fraction, solid, contents: { cells: [], masses: [] }, ignition: null, pilot: null, burner };
  return createSolver(scene, { contentsFuel: INERT_FUEL, ignitionFuel: INERT_FUEL, seed: 1, dt: DT, ...options });
}

const fields = (sim) => [sim.T, sim.Ts, sim.Y, sim.u, sim.v, sim.w, sim.rho, sim.p, sim.fuelMass];
const solidCap = (sim, c) => sim.inertC[c] + skinMass(sim, c) * (sim.fuels[sim.fuelKind[c]]?.heatCapacity ?? sim.P.fuelHeatCapacity) + sim.moisture[c] * 4186;

test("items 12 and 14 are off by default, and set to 0 a validation burner's run is the default's bit for bit", () => {
  assert.equal(DEFAULTS.burnerFlameRays, 0);
  assert.equal(DEFAULTS.flameRadiantOnce, 0);
  const g = box([8, 8, 8]);
  const make = (options) => buildSim(g, 0.2, { layers: [[[3, 0, 3]]], fuel: SOOTY, chi: 0.2, q: 2e4, options });
  const a = make({});
  const b = make({ burnerFlameRays: 0, flameRadiantOnce: 0 });
  const on = make({ burnerFlameRays: 1, flameRadiantOnce: 1 });
  for (let s = 0; s < 30; s += 1) {
    step(a, DT);
    step(b, DT);
    step(on, DT);
  }
  const fa = fields(a), fb = fields(b);
  for (let q = 0; q < fa.length; q += 1) assert.deepEqual(fb[q], fa[q], `field ${q}`);
  assert.deepEqual(b.stats, a.stats);
  for (const k of ["burnerRadiatedOut", "burnerRays", "burnerCrossings", "flameSilenced", "flameCleared"]) assert.equal(k in a.stats, false, k);
  // Not vacuous: the same scene with both items on departs.
  assert.notDeepEqual(on.T, a.T);
  assert.ok(on.stats.burnerRays === 30 * 16 && on.stats.flameSilenced > 0);
});

test("item 12: rays from a centre flame cell share the walls of a cube equally, and every step's radiant output closes", () => {
  const g = box([9, 9, 9]);
  const sim = buildSim(g, 0.2, { layers: [[[4, 4, 4]]], options: { burnerFlameRays: 1 } });
  const b = sim.burner;
  const T0 = sim.T.slice(), Ts0 = sim.Ts.slice(), Y0 = sim.Y.slice(), rho0 = sim.rho.slice();
  const caps = Float64Array.from({ length: sim.N }, (_, c) => Math.max(solidCap(sim, c), 1e-6));
  const groups = new Float64Array(6);
  const steps = 300;
  let radiant = 0, worst = 0, gas = 0;
  for (let s = 0; s < steps; s += 1) {
    const r0 = b.radiant;
    const o0 = sim.stats.burnerRadiatedOut || 0;
    burnerStep(sim, DT);
    const e = b.radiant - r0;
    radiant += e;
    let taken = 0;
    const w = sim.work;
    for (let c = 0; c < sim.N; c += 1) {
      if (w.burnerGas[c]) {
        const J = w.burnerGas[c] * sim.rho[c] * mixtureCp(sim.Y, c * NS) * sim.V;
        gas += J;
        taken += J;
      }
      if (w.burnerSolid[c]) {
        const J = w.burnerSolid[c] * caps[c];
        groups[g.wallOf(...coords(g, c))] += J;
        taken += J;
      }
    }
    assert.equal(sim.wall, null, "lumped walls: no one-dimensional wall ends");
    const out = sim.stats.burnerRadiatedOut - o0;
    worst = Math.max(worst, Math.abs(e - taken - out) / e);
    sim.T.set(T0);
    sim.Ts.set(Ts0);
    sim.Y.set(Y0);
    sim.rho.set(rho0);
    sim.steps += 1;
  }
  assert.ok(worst <= 1e-9, `energy: worst step ${worst}`);
  assert.equal(gas, 0, "transparent gas takes nothing");
  assert.equal(sim.stats.burnerRays, steps * 16);
  const N = steps * 16;
  const tol = 4 * Math.sqrt((1 / 6) * (5 / 6) / N);
  for (let q = 0; q < 6; q += 1) assert.ok(Math.abs(groups[q] / radiant - 1 / 6) <= tol, `wall ${q}: ${groups[q] / radiant} against 1/6 within ${tol}`);
});

test("item 14: the flame's cells stay silent in the radiation stage, and what they would have emitted goes to flameSilenced", () => {
  const g = box([8, 8, 8]);
  const layers = [0, 1, 2].map((j) => [[3, j, 3], [4, j, 3], [3, j, 4], [4, j, 4]]);
  const flame = layers.flat().map(([i, j, k]) => g.cell(i, j, k));
  const make = (options) => buildSim(g, 0.2, { layers, fuel: SOOTY, options });
  const on = make({ flameRadiantOnce: 1 });
  const off = make({});
  const Ys = 1e-2;
  for (const c of flame) {
    for (let s = 0; s < NS; s += 1) on.Y[c * NS + s] = 0;
    on.Y[c * NS + SPECIES.O2] = 0.232 * (1 - Ys);
    on.Y[c * NS + SPECIES.SOOT] = Ys;
    on.T[c] = 1200;
    on.rho[c] = gasDensity(on.T[c], on.Y, c * NS);
  }
  burnerStep(on, DT);
  // The same state, item off, takes the radiation stage alone.
  off.T.set(on.T);
  off.Ts.set(on.Ts);
  off.Y.set(on.Y);
  off.rho.set(on.rho);
  const before = { T: on.T.slice(), Y: on.Y.slice(), rho: on.rho.slice(), Ts: on.Ts.slice() };
  const rad0 = on.stats.radiated, sil0 = on.stats.flameSilenced;
  const offRad0 = off.stats.radiated;
  radiationStage(on, DT);
  radiationStage(off, DT);
  for (const c of flame) {
    assert.ok(Object.is(on.T[c], before.T[c]) && Object.is(on.rho[c], before.rho[c]), `flame cell ${c} kept its T and rho`);
    for (let s = 0; s < NS; s += 1) assert.ok(Object.is(on.Y[c * NS + s], before.Y[c * NS + s]));
  }
  for (let c = 0; c < on.N; c += 1) if (on.kind[c] !== GAS) assert.ok(Object.is(on.Ts[c], before.Ts[c]), `solid ${c} unchanged`);
  assert.equal(on.stats.radiated, rad0, "stats.radiated unchanged with the item on");
  const silenced = on.stats.flameSilenced - sil0;
  const offRadiated = off.stats.radiated - offRad0;
  assert.ok(silenced > 0 && offRadiated > 0);
  assert.ok(Math.abs(silenced - offRadiated) <= 1e-12 * offRadiated, `flameSilenced ${silenced} J against the item off's radiated ${offRadiated} J`);
});
