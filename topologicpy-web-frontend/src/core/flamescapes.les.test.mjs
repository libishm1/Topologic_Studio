/**
 * LES mode (DEFAULTS.les, 2026-12-02): Deardorff's subgrid viscosity and FDS's
 * eddy dissipation combustion for fine grids. Off by default and, off,
 * nothing changes; on, the burner's fuel burns as vapour by the mixing rate,
 * the subgrid viscosity is finite and non-negative, and the run stays bounded.
 * Run with npm test, or alone: node --test src/core/flamescapes.les.test.mjs
 */
import test from "node:test";
import assert from "node:assert/strict";
import { DEFAULTS, SOLID, burnerEnergy, createSolver, step } from "./flamescapes.js";
import { MATERIAL, gridFor, occupancy, raysFor, volumeFractions } from "./voxelize.js";

function box(x0, y0, z0, x1, y1, z1) {
  const p = [x0, y0, z0, x1, y0, z0, x1, y1, z0, x0, y1, z0, x0, y0, z1, x1, y0, z1, x1, y1, z1, x0, y1, z1];
  const f = [0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4, 2, 3, 7, 2, 7, 6, 1, 2, 6, 1, 6, 5, 0, 4, 7, 0, 7, 3];
  return { positions: Float32Array.from(p), indices: Uint32Array.from(f), material: MATERIAL.STONE };
}
const FUEL = { heatOfCombustion: 17.5e6, yields: { co2: 1.27, co: 0.004, soot: 0.015 }, embers: false, ignitionTemperature: 300 };
const METHANE = { heatOfCombustion: 50e6, yields: { co2: 2.74, co: 0.0, soot: 0.0 }, embers: false, ignitionTemperature: 540, fdsFuel: "methane" };

/** A 2 x 2 x 2 m room on 0.2 m cells, open on one side, a 40 kW methane burner. */
function room() {
  const [W, H, D, h, t] = [2, 2, 2, 0.2, 0.2];
  const meshes = [box(-t, -t, -t, W + t, 0, D + t), box(-t, H, -t, W + t, H + t, D + t), box(-t, 0, -t, W + t, H, 0), box(-t, 0, 0, 0, H, D), box(W, 0, 0, W + t, H, D)];
  const grid = gridFor(meshes, { upAxis: "y", cell: h, margin: 1, headroom: 0, maxCells: 1e6 });
  const fraction = volumeFractions(grid, meshes, { rays: raysFor(grid) });
  const solid = occupancy(grid, fraction);
  const at = (a, b, c) => Math.floor((a - grid.origin[0]) / h) + grid.nx * (Math.floor((b - grid.origin[1]) / h) + grid.ny * Math.floor((c - grid.origin[2]) / h));
  const burner = { cells: [at(1.05, 0.1, 1.05)], hrr: [[0, 4e4], [600, 4e4]], radiantFraction: 0, fuel: METHANE };
  return { grid, fraction, solid, contents: { cells: [], masses: [] }, ignition: null, pilot: null, burner, fuels: { contentsFuel: FUEL, ignitionFuel: FUEL } };
}
function run(options, seconds) {
  const sim = createSolver(room(), { contentsFuel: FUEL, ignitionFuel: FUEL, leakage: [], ...options });
  while (sim.time < seconds - 1e-9) step(sim, Math.min(sim.P.dt, seconds - sim.time));
  return sim;
}

test("off by default; off is the solver as it was, number for number", () => {
  assert.equal(DEFAULTS.les, 0);
  const a = run({}, 5), b = run({ les: 0 }, 5);
  assert.ok(a.T.every((v, i) => v === b.T[i]));
  assert.equal(a.nuT, undefined, "no subgrid field when off");
});

test("on: the burner's fuel is all vapour and the gas burns it; the run stays bounded", () => {
  const sim = run({ les: 1, dt: 0.05 }, 20);
  const b = sim.burner;
  assert.ok(Math.abs(b.released) <= 1e-9 * (burnerEnergy(b, sim.time) - burnerEnergy(b, 0)), `the burner burns nothing itself (${b.released} J)`);
  const table = burnerEnergy(b, sim.time) - burnerEnergy(b, 0);
  assert.ok(Math.abs(b.vapour * b.stoich.heat - table) <= 1e-6 * table, "all its heat leaves as vapour");
  const gasHeat = sim.stats.released;
  assert.ok(gasHeat > 0.5 * table, `the gas released ${gasHeat} of the vapour's ${table} J`);
  for (let c = 0; c < sim.N; c += 1) if (sim.kind[c] !== SOLID) assert.ok(Number.isFinite(sim.T[c]) && sim.T[c] < 3000, `T ${sim.T[c]}`);
});

test("on: the subgrid viscosity is finite and non-negative, and positive somewhere in the plume", () => {
  const sim = run({ les: 1, dt: 0.05 }, 10);
  let most = 0;
  for (let c = 0; c < sim.N; c += 1) {
    assert.ok(Number.isFinite(sim.nuT[c]) && sim.nuT[c] >= 0);
    most = Math.max(most, sim.nuT[c]);
  }
  assert.ok(most > 0, "the plume makes subgrid motion");
});
