/**
 * Item 19 of the fire calibration plan (16.31, 16.32, 16.35, 16.46): a
 * porous cell slows the flow at a rate per unit time, not by a factor each
 * step (porousRate, off by default). Small cases of
 * tools/porous-rate-check.mjs (a)1 and (a)2 on the CPU; that tool holds the
 * full checks, the GPU's among them.
 */
import test from "node:test";
import assert from "node:assert/strict";
import { DEFAULTS, POROUS_REFERENCE_STEP, createSolver, porousFace, projectStage, step } from "./flamescapes.js";
import { MATERIAL, MATERIALS } from "./voxelize.js";

const U32 = 2 ** -24;
const FUEL = { heatOfCombustion: 17.5e6, yields: { co2: 1.27, co: 0.004, soot: 0.015 }, embers: false, ignitionTemperature: 300 };

/** The tool's sealed box: 10 x 10 x 10 cells of 0.20 m, its 8 x 8 x 8 inside porous (contents of no mass). */
function box(dt, options) {
  const nx = 10, ny = 10, nz = 10, h = 0.2, N = nx * ny * nz;
  const grid = { nx, ny, nz, h, origin: [0, 0, 0], axes: [0, 1, 2], cells: N };
  const fraction = new Float32Array(N * MATERIALS);
  const solid = new Uint8Array(N);
  const cells = [];
  for (let k = 0; k < nz; k += 1) for (let j = 0; j < ny; j += 1) for (let i = 0; i < nx; i += 1) {
    const c = i + nx * (j + ny * k);
    if (i === 0 || j === 0 || k === 0 || i === nx - 1 || j === ny - 1 || k === nz - 1) {
      solid[c] = 1;
      fraction[c * MATERIALS + MATERIAL.STONE] = 1;
    } else cells.push(c);
  }
  const scene = { grid, fraction, solid, contents: { cells, masses: cells.map(() => 0) }, ignition: null, pilot: null, fuels: { contentsFuel: FUEL, ignitionFuel: FUEL } };
  return createSolver(scene, { contentsFuel: FUEL, ignitionFuel: FUEL, gravity: 0, vorticity: 0, projection: 1000, projectionTolerance: 0, seed: 1, dt, ...options });
}

/** (a)2: a circulation in the porous box, projectStage alone to t = 1 s; the largest |u - u_ref| against exp(-beta2 t) and its bound. */
function freeDecay(dt, options) {
  const sim = box(dt, options);
  const { nx, ny, nz, h } = sim.grid;
  const N = sim.N;
  const psi = (I, J) => (I >= 1 && I <= nx - 1 && J >= 1 && J <= ny - 1 ? Math.sin((Math.PI * (I - 1)) / (nx - 2)) * Math.sin((Math.PI * (J - 1)) / (ny - 2)) : 0);
  const uA = (i, j, k) => i + (nx + 1) * (j + ny * k), vA = (i, j, k) => i + nx * (j + (ny + 1) * k);
  const u = new Float64Array(sim.u.length), v = new Float64Array(sim.v.length);
  for (let k = 1; k < nz - 1; k += 1) {
    for (let j = 1; j < ny - 1; j += 1) for (let i = 1; i < nx; i += 1) u[uA(i, j, k)] = (psi(i, j + 1) - psi(i, j)) / h;
    for (let j = 1; j < ny; j += 1) for (let i = 1; i < nx - 1; i += 1) v[vA(i, j, k)] = -(psi(i + 1, j) - psi(i, j)) / h;
  }
  let big = 0;
  for (const a of [u, v]) for (let q = 0; q < a.length; q += 1) big = Math.max(big, Math.abs(a[q]));
  for (const a of [u, v]) for (let q = 0; q < a.length; q += 1) a[q] /= big;
  sim.u.set(u);
  sim.v.set(v);
  sim.work = { expand: new Float64Array(N) };
  const start = { u: Float64Array.from(sim.u), v: Float64Array.from(sim.v) };
  const beta2 = (2 * Math.log(1 / sim.P.porousVelocity)) / POROUS_REFERENCE_STEP;
  const steps = Math.round(1 / dt);
  for (let s = 1; s <= steps; s += 1) {
    sim.work.u0 = Float32Array.from(sim.u);
    sim.work.v0 = Float32Array.from(sim.v);
    sim.work.w0 = Float32Array.from(sim.w);
    projectStage(sim, dt);
  }
  const decay = Math.exp(-beta2 * steps * dt);
  let worst = 0, refMax = 0;
  for (const [arr, a0] of [[sim.u, start.u], [sim.v, start.v]]) {
    for (let q = 0; q < arr.length; q += 1) {
      const r = decay * a0[q];
      refMax = Math.max(refMax, Math.abs(r));
      worst = Math.max(worst, Math.abs(arr[q] - r));
    }
  }
  return { worst, bound: 8 * steps * U32 * refMax, refMax, u: Float64Array.from(sim.u) };
}

test("item 19 is off by default, and set to 0 a porous box's run is the default's bit for bit", () => {
  assert.equal(DEFAULTS.porousRate, 0);
  const a = box(0.1, { gravity: DEFAULTS.gravity, vorticity: DEFAULTS.vorticity, projection: DEFAULTS.projection, projectionTolerance: DEFAULTS.projectionTolerance });
  const b = box(0.1, { gravity: DEFAULTS.gravity, vorticity: DEFAULTS.vorticity, projection: DEFAULTS.projection, projectionTolerance: DEFAULTS.projectionTolerance, porousRate: 0 });
  for (const sim of [a, b]) for (let c = 0; c < sim.N; c += 1) if (sim.kind[c] !== 2) sim.T[c] = 600 - 0.5 * c;
  for (let s = 0; s < 20; s += 1) {
    step(a, 0.1);
    step(b, 0.1);
  }
  for (const k of ["T", "Y", "u", "v", "w", "rho", "p"]) assert.deepEqual(b[k], a[k], k);
  assert.deepEqual(b.stats, a.stats);
});

test("item 19: porousFace is the exact integral of the drag over the step", () => {
  const T0 = POROUS_REFERENCE_STEP;
  for (const m of [0.5, 0.1]) for (const dt of [0.1, 0.025]) for (const n of [0, 1, 2]) for (const [u0, us] of [[0, 1], [1, -1], [-10, 0.1], [1e-6, 0]]) {
    const got = porousFace(u0, us, n, m, dt);
    const x = (n * Math.log(1 / m) * dt) / T0;
    const e = x > 0 ? Math.exp(-x) : 1;
    const phi = x > 0 ? -Math.expm1(-x) / x : 1;
    const ut = n === 0 ? us : e * u0 + phi * (us - u0);
    const rel = (a, b) => (b === 0 ? Math.abs(a) : Math.abs(a - b) / Math.abs(b));
    assert.ok(rel(got.e, e) <= 1e-12 && rel(got.phi, phi) <= 1e-12 && rel(got.uTilde, ut) <= 1e-12, `m ${m}, dt ${dt}, n ${n}, u0 ${u0}, u* ${us}`);
    if (n === 0) assert.ok(got.e === 1 && got.phi === 1 && Object.is(got.uTilde, us));
  }
});

test("item 19: a circulation in a porous box decays as exp(-beta2 t) at any step; with the item off it depends on the step", () => {
  for (const dt of [0.1, 0.05]) {
    const r = freeDecay(dt, { porousRate: 1 });
    assert.ok(r.worst <= r.bound, `dt ${dt}: largest |u - u_ref| ${r.worst} against ${r.bound}`);
  }
  const a = freeDecay(0.1, {}), b = freeDecay(0.05, {});
  let diff = 0;
  for (let q = 0; q < a.u.length; q += 1) diff = Math.max(diff, Math.abs(a.u[q] - b.u[q]));
  assert.ok(diff > 100 * (a.bound + b.bound), `item off: the two steps differ by ${diff} m/s at 1 s`);
});
