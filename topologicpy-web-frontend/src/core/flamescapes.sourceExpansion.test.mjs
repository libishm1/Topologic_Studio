/**
 * Item 16 of the fire calibration plan (16.19, 16.24, 16.28): the gas a
 * source adds pushes out the gas it displaces (sourceExpansion, off by
 * default). A small case of tools/source-expansion-check.mjs (b), its open
 * box; that tool holds the full checks.
 */
import test from "node:test";
import assert from "node:assert/strict";
import { DEFAULTS, MOLAR, NS, P_AMBIENT, R_GAS, SOLID, SPECIES, changeGas, createSolver, gasDensity, step } from "./flamescapes.js";
import { MATERIALS } from "./voxelize.js";

const INERT_FUEL = { heatOfCombustion: 17.5e6, yields: { co2: 1.27, co: 0.004, soot: 0.015 }, embers: false, ignitionTemperature: 300 };
// 16.19's common settings: no buoyancy, no confinement, no radiation, no exchange between cells but by the flow.
const COMMON = { dt: 0.1, seed: 1, gravity: 0, vorticity: 0, emitAbove: 1e9, wallConvection: 0, conductivity: 0, diffusivity: 0 };
const MOLAR_N2 = 0.028;
const at = (g, i, j, k) => i + g.nx * (j + g.ny * k);
const uAt = (g, i, j, k) => i + (g.nx + 1) * (j + g.ny * k);

/** 16.19 (b)'s room: 12 x 8 x 10 cells, 6 x 5 x 6 open cells in walls one cell thick, an opening 2 wide and 3 high in its x-high wall. */
function openBox(h, options) {
  const nx = 12, ny = 8, nz = 10, N = nx * ny * nz;
  const grid = { nx, ny, nz, h, origin: [0, 0, 0], axes: [0, 1, 2], upAxis: "y", cells: N };
  const fraction = new Float32Array(N * MATERIALS);
  const solid = new Uint8Array(N);
  for (let k = 0; k < nz; k += 1) for (let j = 0; j < ny; j += 1) for (let i = 0; i < nx; i += 1) {
    const inX = i >= 1 && i <= 8, inZ = k >= 1 && k <= 8, inY = j <= 5;
    let s = ((i === 1 || i === 8) && inY && inZ) || ((k === 1 || k === 8) && inY && inX) || (j === 5 && inX && inZ);
    if (i === 8 && j <= 2 && (k === 4 || k === 5)) s = false;
    if (!s) continue;
    const c = at(grid, i, j, k);
    solid[c] = 1;
    fraction[c * MATERIALS] = 1;
  }
  const scene = { grid, fraction, solid, contents: { cells: [], masses: [] }, ignition: null, pilot: null };
  const sim = createSolver(scene, { contentsFuel: INERT_FUEL, ignitionFuel: INERT_FUEL, ...COMMON, ...options });
  // Every open cell nitrogen at ambient.
  for (let c = 0; c < sim.N; c += 1) {
    if (sim.kind[c] === SOLID) continue;
    for (let q = 0; q < NS; q += 1) sim.Y[c * NS + q] = 0;
    sim.rho[c] = gasDensity(sim.T[c], sim.Y, c * NS);
  }
  return sim;
}

function cellMoles(sim, c) {
  const m = sim.rho[c] * sim.V;
  let n = 0, rest = m;
  for (let q = 0; q < NS; q += 1) {
    const mq = sim.Y[c * NS + q] * m;
    n += mq / MOLAR[q];
    rest -= mq;
  }
  return n + Math.max(0, rest) / MOLAR_N2;
}

/** The tool's steady source: a share x of each of 8 source cells' moles a step, as CO; `steps` steps. */
function run(options, steps, x = 1e-2) {
  const h = 0.2;
  const sim = openBox(h, options);
  const g = sim.grid;
  const src = [], room = [], faces = [];
  for (const k of [4, 5]) for (const j of [1, 2]) for (const i of [4, 5]) src.push(at(g, i, j, k));
  for (let k = 2; k <= 7; k += 1) for (let j = 0; j <= 4; j += 1) for (let i = 2; i <= 7; i += 1) room.push(at(g, i, j, k));
  for (const k of [4, 5]) for (const j of [0, 1, 2]) faces.push(uAt(g, 8, j, k));
  const isSrc = new Set(src);
  let worstD = 0, Q = 0, Vdot = 0;
  for (let s = 1; s <= steps; s += 1) {
    const xc = new Map();
    Vdot = 0;
    for (const c of src) {
      const n = cellMoles(sim, c);
      const d = x * n * MOLAR[SPECIES.CO];
      const delta = new Float64Array(NS);
      delta[SPECIES.CO] = d;
      xc.set(c, d / MOLAR[SPECIES.CO] / n);
      Vdot += ((d / sim.P.dt) * R_GAS * sim.T[c]) / (P_AMBIENT * MOLAR[SPECIES.CO]);
      changeGas(sim, c, delta);
    }
    step(sim, sim.P.dt);
    if (options.sourceExpansion) {
      const D = sim.work.expand;
      for (const c of room) worstD = Math.max(worstD, Math.abs(D[c] * sim.P.dt - (isSrc.has(c) ? Math.log1p(xc.get(c)) : 0)));
    }
    Q = 0;
    for (const f of faces) Q += sim.u[f] * h * h;
  }
  return { sim, worstD, Q, Vdot };
}

const fields = (sim) => [sim.T, sim.Ts, sim.Y, sim.u, sim.v, sim.w, sim.rho, sim.p];

test("item 16 is off by default, and set to 0 a run with sources is the default's bit for bit", () => {
  assert.equal(DEFAULTS.sourceExpansion, 0);
  const a = run({}, 20).sim;
  const b = run({ sourceExpansion: 0 }, 20).sim;
  const fa = fields(a), fb = fields(b);
  for (let q = 0; q < fa.length; q += 1) assert.deepEqual(fb[q], fa[q], `field ${q}`);
  assert.deepEqual(b.stats, a.stats);
  for (const k of ["sourceMoles", "sourceVolume", "sourceShortfall"]) assert.equal(k in a.stats, false, k);
});

test("item 16: a source's moles enter the expansion as ln(1 + x), and the room pushes their volume out of its opening", () => {
  const on = run({ sourceExpansion: 1, projection: 1000, projectionTolerance: 0 }, 60);
  const off = run({ projection: 1000, projectionTolerance: 0 }, 10);
  assert.ok(on.worstD <= 2 ** -23, `D dt against ln(1 + x_c): worst ${on.worstD}`);
  assert.ok(on.sim.stats.sourceMoles > 0 && on.sim.stats.sourceVolume > 0);
  // With the item the opening carries the source's volume flow out (the tool's (b)3 bound is x/2 + 2e-4; 1e-3 here
  // leaves room for rounding); without it the reset deletes the displaced gas.
  assert.ok(Math.abs(on.Q - on.Vdot) <= (1e-2 / 2 + 1e-3) * on.Vdot, `flow out ${on.Q} m^3/s against V-dot ${on.Vdot}`);
  assert.ok(Math.abs(off.Q) <= 0.01 * off.Vdot, `item off: flow out ${off.Q} m^3/s`);
});
