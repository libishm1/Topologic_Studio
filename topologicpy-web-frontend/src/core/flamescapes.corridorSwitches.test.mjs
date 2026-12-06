/**
 * The corridor switches (2026-12-02): confinementWallFree (no confinement
 * force in a gas cell beside a solid) and wallConvectionFds (FDS's natural
 * convection, h = C |dT|^(1/3), for the walls). Both on by default since
 * 2026-12-06; each changes the run against the other.
 * Run with npm test, or alone: node --test src/core/flamescapes.corridorSwitches.test.mjs
 */
import test from "node:test";
import assert from "node:assert/strict";
import { DEFAULTS, SOLID, createSolver, step } from "./flamescapes.js";
import { MATERIAL, gridFor, occupancy, raysFor, volumeFractions } from "./voxelize.js";

function box(x0, y0, z0, x1, y1, z1) {
  const p = [x0, y0, z0, x1, y0, z0, x1, y1, z0, x0, y1, z0, x0, y0, z1, x1, y0, z1, x1, y1, z1, x0, y1, z1];
  const f = [0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4, 2, 3, 7, 2, 7, 6, 1, 2, 6, 1, 6, 5, 0, 4, 7, 0, 7, 3];
  return { positions: Float32Array.from(p), indices: Uint32Array.from(f), material: MATERIAL.STONE };
}
const FUEL = { heatOfCombustion: 17.5e6, yields: { co2: 1.27, co: 0.004, soot: 0.015 }, embers: false, ignitionTemperature: 300 };

/** A 6 x 2.4 x 1.6 m corridor open at its x = 6 end, a 50 kW burner near x = 1. */
function corridor() {
  const [L, H, W, h, t] = [6, 2.4, 1.6, 0.4, 0.4];
  const meshes = [box(-t, -t, -t, L, 0, W + t), box(-t, H, -t, L, H + t, W + t), box(-t, 0, -t, L, H, 0), box(-t, 0, W, L, H, W + t), box(-t, 0, 0, 0, H, W)];
  const grid = gridFor(meshes, { upAxis: "y", cell: h, margin: 1, headroom: 0, maxCells: 1e6 });
  const fraction = volumeFractions(grid, meshes, { rays: raysFor(grid) });
  const solid = occupancy(grid, fraction);
  const at = (a, b, c) => Math.floor((a - grid.origin[0]) / h) + grid.nx * (Math.floor((b - grid.origin[1]) / h) + grid.ny * Math.floor((c - grid.origin[2]) / h));
  const burner = { cells: [at(1, 0.2, W / 2)], hrr: [[0, 5e4], [600, 5e4]], radiantFraction: 0, fuel: FUEL };
  return { grid, fraction, solid, contents: { cells: [], masses: [] }, ignition: null, pilot: null, burner, fuels: { contentsFuel: FUEL, ignitionFuel: FUEL } };
}
function run(options, seconds = 20) {
  const sim = createSolver(corridor(), { contentsFuel: FUEL, ignitionFuel: FUEL, leakage: [], ...options });
  while (sim.time < seconds - 1e-9) step(sim, Math.min(sim.P.dt, seconds - sim.time));
  return sim;
}
const same = (a, b) => a.T.every((v, i) => v === b.T[i]) && a.Ts.every((v, i) => v === b.Ts[i]);

test("both on by default (2026-12-06)", () => {
  assert.equal(DEFAULTS.confinementWallFree, 1);
  assert.equal(DEFAULTS.wallConvectionFds, 1);
});

test("off changes nothing; each on changes the run", () => {
  const base = run({ confinementWallFree: 0, wallConvectionFds: 0 }), again = run({ confinementWallFree: 1, wallConvectionFds: 1 });
  assert.ok(same(run({}), again), "the default is both on, number for number");
  assert.ok(!same(base, run({ confinementWallFree: 1, wallConvectionFds: 0 })), "wall-free confinement changes the flow");
  assert.ok(!same(base, run({ confinementWallFree: 0, wallConvectionFds: 1 })), "FDS's wall convection changes the walls' heat");
});

test("FDS's wall convection takes less heat into the walls than the fixed 10 W/(m2 K) here (dT under about 300 K)", () => {
  const wallHeat = (sim) => sim.Ts.reduce((a, T, c) => a + (sim.kind[c] === SOLID ? T - sim.P.ambient : 0), 0);
  const fixed = run({ wallConvectionFds: 0 }), fds = run({ wallConvectionFds: 1 });
  assert.ok(wallHeat(fds) < wallHeat(fixed), `${wallHeat(fds)} against ${wallHeat(fixed)}`);
});
