/**
 * Item 17 of the fire calibration plan (16.26, 16.27, 16.37): a porous
 * cell's exchanges in conduction solved together (porousExchange, off by
 * default). A small case of tools/porous-exchange-check.mjs (a)2 and (a)4 on
 * the CPU, its burnt-out scene; that tool holds the full checks, the GPU's
 * among them.
 */
import test from "node:test";
import assert from "node:assert/strict";
import { DEFAULTS, NS, conductionStage, createSolver, exchange, gasDensity, mixtureCp, step } from "./flamescapes.js";
import { MATERIAL, MATERIALS } from "./voxelize.js";
import { fuelsFor } from "./fireClasses.js";

const DT = 0.1;
const GAS = 0, POROUS = 1, SOLID = 2;
const classA = fuelsFor("A");
const ulp = (x) => {
  const a = Math.abs(x);
  return a > 0 ? 2 ** (Math.floor(Math.log2(a)) - 23) : 2 ** -149;
};

/** The tool's burnt-out scene: 7 x 6 x 7 cells in lumped stone, B (3, 1, 3) the first item with `fuel` kg, contents around it. */
function burntOut(h, fuel, options = {}) {
  const nx = 7, ny = 6, nz = 7, N = nx * ny * nz, M = MATERIALS;
  const grid = { nx, ny, nz, h, origin: [0, 0, 0], axes: [0, 1, 2], upAxis: "y", cells: N };
  const at = (i, j, k) => i + nx * (j + ny * k);
  const solid = new Uint8Array(N), fraction = new Float32Array(N * M);
  for (let k = 0; k < nz; k += 1) for (let j = 0; j < ny; j += 1) for (let i = 0; i < nx; i += 1) {
    if (i === 0 || i === nx - 1 || j === 0 || j === ny - 1 || k === 0 || k === nz - 1) {
      solid[at(i, j, k)] = 1;
      fraction[at(i, j, k) * M + MATERIAL.STONE] = 1;
    }
  }
  const B = at(3, 1, 3), floorContents = [at(2, 1, 3), at(4, 1, 3), at(3, 1, 2)], above = at(3, 2, 3);
  const contents = { cells: [...floorContents, above, B], masses: [1, 1, 1, 1, 0] };
  const scene = { grid, fraction, solid, contents, ignition: { cell: B, mass: fuel, area: DEFAULTS.itemArea }, pilot: null, fuels: classA };
  const sim = createSolver(scene, { contentsFuel: classA.contentsFuel, ignitionFuel: classA.ignitionFuel, dt: DT, seed: 1, maxParticles: 0, emitAbove: 1e9, ...options });
  sim.moisture[B] = 0;
  for (const c of [B, ...floorContents]) sim.inertK[c] = 2.5;
  sim.inertK[above] = 0;
  for (let c = 0; c < N; c += 1) {
    if (sim.kind[c] === SOLID) sim.Ts[c] = 293.85;
    else sim.T[c] = 325;
  }
  for (const c of floorContents) sim.Ts[c] = 330;
  sim.Ts[above] = 912;
  sim.T[above] = 900;
  sim.Ts[B] = 385.14;
  sim.T[B] = 336.88;
  sim.T[at(3, 1, 4)] = 400;
  for (let c = 0; c < N; c += 1) if (sim.kind[c] !== SOLID) sim.rho[c] = gasDensity(sim.T[c], sim.Y, c * NS);
  return { sim, B };
}

/** B's star over its porous exchanges from the starting state (16.26 point 6): T*, the bound, and the least and greatest partner. */
function starOf(sim, B) {
  const { nx, ny, nz, h } = sim.grid;
  const A = h * h, P = sim.P;
  const fuelCp = (c) => sim.fuels[sim.fuelKind[c]].heatCapacity ?? P.fuelHeatCapacity;
  const solidC = (c) => sim.inertC[c] + Math.min(sim.fuelMass[c], P.skinDensity * sim.area[c]) * fuelCp(c) + sim.moisture[c] * 4186;
  const gasC = (c) => sim.rho[c] * mixtureCp(sim.Y, c * NS) * sim.V;
  const C = (q) => ((q & 1) === 0 ? (sim.kind[q >> 1] !== GAS ? solidC(q >> 1) : 0) : sim.kind[q >> 1] !== SOLID ? gasC(q >> 1) : 0);
  const T = (q) => ((q & 1) === 0 ? sim.Ts[q >> 1] : sim.T[q >> 1]);
  const ex = [];
  const own = (c) => { if (sim.kind[c] === POROUS) ex.push([2 * c, 2 * c + 1, P.convection * Math.max(sim.area[c], A), true]); };
  const face = (c, n) => {
    if (sim.kind[n] === GAS) ex.push([2 * c, 2 * n + 1, (sim.kind[c] === SOLID ? P.wallConvection : P.convection) * A, sim.kind[c] === POROUS]);
    else if (C(2 * n) > 0) ex.push([2 * c, 2 * n, (0.5 * (Math.max(sim.inertK[c], 0.1) + Math.max(sim.inertK[n], 0.1)) * A) / h, sim.kind[c] === POROUS || sim.kind[n] === POROUS]);
  };
  for (let c = 0; c < sim.N; c += 1) {
    if (sim.kind[c] === GAS || !(C(2 * c) > 0)) continue;
    own(c);
    const i = c % nx, j = Math.floor(c / nx) % ny, k = Math.floor(c / (nx * ny));
    for (const [a, b, d] of [[1, 0, 0], [0, 1, 0], [0, 0, 1], [-1, 0, 0], [0, -1, 0], [0, 0, -1]]) {
      if (i + a < 0 || j + b < 0 || k + d < 0 || i + a >= nx || j + b >= ny || k + d >= nz) continue;
      const n = i + a + nx * (j + b + ny * (k + d));
      if (sim.kind[n] === GAS || n > c) face(c, n);
    }
  }
  const S = new Map();
  for (const [a, b, G, por] of ex) if (por) for (const q of [a, b]) S.set(q, (S.get(q) || 0) + G);
  const sB = 2 * B, CB = C(sB), SB = S.get(sB);
  const parts = ex.filter((e) => e[3] && (e[0] === sB || e[1] === sB)).map(([a, b, G]) => {
    const o = a === sB ? b : a;
    return { w: G / SB, T: T(o), aShare: CB * (G / SB), bShare: C(o) * (G / S.get(o)) };
  });
  const Tstar = parts.reduce((s, p) => s + p.w * p.T, 0);
  const decay = Math.exp((-SB * DT) / CB);
  const bound = parts.reduce((s, p) => s + p.w * Math.abs(T(sB) - p.T) * (p.aShare / (p.aShare + p.bShare) + decay), 0);
  const temps = [T(sB), T(sB + 1), ...parts.map((p) => p.T)];
  return { Tstar, bound, lo: Math.min(...temps), hi: Math.max(...temps) };
}

test("item 17 is off by default, and set to 0 a run with contents is the default's bit for bit", () => {
  assert.equal(DEFAULTS.porousExchange, 0);
  const a = burntOut(0.2, 1e-2).sim;
  const b = burntOut(0.2, 1e-2, { porousExchange: 0 }).sim;
  for (let s = 0; s < 20; s += 1) {
    step(a, DT);
    step(b, DT);
  }
  for (const k of ["T", "Ts", "Y", "u", "v", "w", "rho", "p", "fuelMass"]) assert.deepEqual(b[k], a[k], k);
  assert.deepEqual(b.stats, a.stats);
});

test("item 17: a nearly burnt-out porous cell ends one conduction stage at its partners' weighted mean, not at the last body it met", () => {
  assert.equal(typeof exchange, "function");
  for (const fuel of [1e-5, 1e-7]) {
    const on = burntOut(0.2, fuel, { porousExchange: 1 });
    const off = burntOut(0.2, fuel);
    const st = starOf(on.sim, on.B);
    conductionStage(on.sim, DT);
    conductionStage(off.sim, DT);
    const Ts = on.sim.Ts[on.B], T = on.sim.T[on.B];
    // (a)2: the limit, within 16.26 point 6's bound plus 4 float32 steps.
    assert.ok(Math.abs(Ts - st.Tstar) <= st.bound + 4 * ulp(Math.max(st.Tstar, Ts)), `${fuel} kg: T_s' ${Ts} K against T* ${st.Tstar} K (bound ${st.bound})`);
    // (a)4: between the least and the greatest of B's own and its partners' starting temperatures.
    for (const x of [Ts, T]) assert.ok(x >= st.lo - 2 * ulp(st.lo) && x <= st.hi + 2 * ulp(st.hi), `${fuel} kg: ${x} K within ${st.lo} to ${st.hi} K`);
    // The item off leaves the cell at the last body it met, far from T*.
    const offTs = off.sim.Ts[off.B];
    assert.ok(Math.abs(offTs - st.Tstar) > 10 * (st.bound + 4 * ulp(st.Tstar)), `${fuel} kg, item off: T_s' ${offTs} K against T* ${st.Tstar} K`);
  }
});
