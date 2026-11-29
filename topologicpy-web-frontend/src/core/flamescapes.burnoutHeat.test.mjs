/**
 * Item 18 of the fire calibration plan (16.33, 16.34, 16.38, 16.41, 16.48):
 * burn-out's last heat goes to the cell's gas, and no flame front from a
 * solid of no capacity (burnoutHeat, off by default). Small cases of
 * tools/burnout-heat-check.mjs (a), its isolated cell, on the CPU; that tool
 * holds the full checks, the GPU's among them.
 */
import test from "node:test";
import assert from "node:assert/strict";
import { DEFAULTS, POROUS, Y_O2_AIR, arrhenius, chemistryStage, createSolver, gasDensity, mixtureCp, step, survives } from "./flamescapes.js";
import { MATERIALS } from "./voxelize.js";

const DT = 0.1;
const CENTRE = 13;
const CLASS_A = { heatOfCombustion: 17.5e6, yields: { co2: 1.27, co: 0.004, soot: 0.015 }, embers: true, ignitionTemperature: 300 };
const AIR = [0, 0.232, 0, 0, 0, 0];
const TA32 = Math.fround(DEFAULTS.ambient);
const ulp = (x) => {
  const a = Math.abs(Math.fround(x));
  return a === 0 ? 2 ** -149 : 2 ** (Math.floor(Math.log2(a)) - 23);
};

/** The tool's isolated cell: 3 x 3 x 3 porous cells, the centre a first item of `mass` kg of class A, its solid at Ts, the gas air at Tg. */
function isolated({ mass, Ts = 1300, Tg = 900, options = {} }) {
  const N = 27;
  const grid = { nx: 3, ny: 3, nz: 3, h: 0.2, origin: [0, 0, 0], axes: [0, 1, 2], upAxis: "y", cells: N };
  const outer = [];
  for (let c = 0; c < N; c += 1) if (c !== CENTRE) outer.push(c);
  const scene = { grid, fraction: new Float32Array(N * MATERIALS), solid: new Uint8Array(N), contents: { cells: outer, masses: outer.map(() => 0) }, ignition: { cell: CENTRE, mass, area: 1.08 }, pilot: null, fuels: { contentsFuel: CLASS_A, ignitionFuel: CLASS_A } };
  const sim = createSolver(scene, { contentsFuel: CLASS_A, ignitionFuel: CLASS_A, dt: DT, seed: 1, emitAbove: 1e9, gasA: 0, ...options });
  sim.moisture.fill(0);
  for (let c = 0; c < N; c += 1) {
    sim.T[c] = Tg;
    for (let s = 0; s < 6; s += 1) sim.Y[c * 6 + s] = AIR[s];
    sim.rho[c] = gasDensity(sim.T[c], sim.Y, c * 6);
  }
  sim.Ts[CENTRE] = Ts;
  return sim;
}

/** The chemistry stage's rates for the centre, in float64 as the code computes them (the tool's transcription). */
function transcribe(sim, c) {
  const P = sim.P, st = sim.stoich[sim.fuelKind[c]];
  const yO = sim.Y[c * 6 + 1];
  const o2 = yO * (sim.rho[c] * sim.V);
  const f = sim.fuelMass[c];
  const skin = Math.min(f, P.skinDensity * sim.area[c]);
  const ko = arrhenius(P.oxidationA, P.oxidationE, sim.Ts[c]) * (yO / Y_O2_AIR);
  let dOx = skin * (1 - survives(ko, DT));
  dOx = Math.min(dOx, o2 / st.o2);
  const starved = 1 - Math.min(1, yO / Y_O2_AIR);
  const kp = arrhenius(P.pyrolysisA, P.pyrolysisE, sim.Ts[c]) * (0.25 + 0.75 * starved);
  const dPy = Math.max(0, skin - dOx) * (1 - survives(kp, DT));
  let left = f;
  if (dOx > 0) left = Math.fround(left - dOx);
  if (dPy > 0) left = Math.fround(left - dPy);
  const burnout = sim.kind[c] === POROUS && sim.inertC[c] === 0 && !(st.ash > 0 && dOx > 0) && left <= 1e-7;
  let Qb = 0;
  if (dOx > 0) Qb += dOx * st.heat;
  if (dPy > 0) Qb -= dPy * P.pyrolysisHeat;
  return { burnout, Qb };
}

const FIELDS = ["T", "Ts", "rho", "Y", "fuelMass", "moisture", "kind", "burning", "inertC", "solidLoss", "u", "v", "w", "p"];

test("item 18 is off by default, and set to 0 a burning cell's run is the default's bit for bit", () => {
  assert.equal(DEFAULTS.burnoutHeat, 0);
  const a = isolated({ mass: 1e-3 });
  const b = isolated({ mass: 1e-3, options: { burnoutHeat: 0 } });
  for (let s = 0; s < 30; s += 1) {
    step(a, DT);
    step(b, DT);
  }
  for (const k of FIELDS) assert.deepEqual(b[k], a[k], k);
  assert.deepEqual(b.stats, a.stats);
  for (const k of ["burnoutHeat", "burnouts"]) assert.equal(k in a.stats, false, k);
});

test("item 18: a cell's last fuel heats its own gas, and the cell that turns gas keeps no solid temperature", () => {
  for (const mass of [1e-6, 2.93e-4]) {
    const on = isolated({ mass, options: { burnoutHeat: 1 } });
    const off = isolated({ mass });
    const tr = transcribe(on, CENTRE);
    assert.ok(tr.burnout, `${mass} kg: the call burns the cell out`);
    const T0 = on.T[CENTRE];
    chemistryStage(on, DT);
    chemistryStage(off, DT);
    const c = CENTRE;
    const Cg = on.rho[c] * on.V * mixtureCp(on.Y, c * 6);
    const ref = T0 + tr.Qb / Cg;
    assert.ok(Math.abs(on.T[c] - ref) <= 2 * ulp(ref), `${mass} kg: T_g ${on.T[c]} K against ${ref} K`);
    assert.ok(Object.is(on.Ts[c], TA32) && on.kind[c] === 0 && on.fuelMass[c] === 0, `${mass} kg: T_s ${on.Ts[c]}, kind ${on.kind[c]}`);
    assert.ok(Math.abs(on.stats.burnoutHeat - tr.Qb) <= 1e-12 * Math.abs(tr.Qb) && on.stats.burnouts === 1);
    // The item off: the heat went into a capacity floored at 1e-6 J/K, and the gas cell keeps that solid temperature.
    assert.ok(off.kind[c] === 0 && off.Ts[c] > 1e6 && off.T[c] === T0, `${mass} kg, item off: T_s ${off.Ts[c]} K`);
  }
});

test("item 18: a cell that does not burn out is untouched by the switch", () => {
  const on = isolated({ mass: 1e-2, options: { burnoutHeat: 1 } });
  const off = isolated({ mass: 1e-2 });
  chemistryStage(on, DT);
  chemistryStage(off, DT);
  for (const k of FIELDS) assert.deepEqual(on[k], off[k], k);
  assert.equal(on.kind[CENTRE], POROUS);
});
