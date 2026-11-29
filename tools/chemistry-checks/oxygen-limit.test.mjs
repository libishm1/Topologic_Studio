/**
 * The oxygen limit in gas combustion (calibration plan 16.61, item 4): the
 * item's two checks that run the whole solver for minutes of a room, moved
 * out of src/core/flamescapes.oxygenLimit.test.mjs unchanged so that npm test
 * stays fast. Run by hand: node --test tools/chemistry-checks/*.test.mjs
 * (about 11 s for these two). The helpers are that file's.
 */
import test from "node:test";
import assert from "node:assert/strict";
import { NS, SOLID, SPECIES, createSolver, oxygenLimitAt, step } from "../../topologicpy-web-frontend/src/core/flamescapes.js";
import { MATERIAL, gridFor, occupancy, raysFor, volumeFractions } from "../../topologicpy-web-frontend/src/core/voxelize.js";

function box(x0, y0, z0, x1, y1, z1, material = MATERIAL.STONE) {
  const p = [x0, y0, z0, x1, y0, z0, x1, y1, z0, x0, y1, z0, x0, y0, z1, x1, y0, z1, x1, y1, z1, x0, y1, z1];
  const f = [0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4, 2, 3, 7, 2, 7, 6, 1, 2, 6, 1, 6, 5, 0, 4, 7, 0, 7, 3];
  return { positions: Float32Array.from(p), indices: Uint32Array.from(f), material };
}

const FUEL = { heatOfCombustion: 17.5e6, yields: { co2: 1.27, co: 0.004, soot: 0.015 }, embers: false, ignitionTemperature: 300 };

/** A W x D x H room, y up, cells of h, walls one cell thick, a door in the x = W wall when `door`; the burner's cells over (bx, bz). */
function roomScene({ W = 4, D = 3, H = 2.4, h = 0.3, door = true, burnerAt = [W / 2, D / 2], layers = 2, hrr, radiantFraction, fuel } = {}) {
  const t = h;
  const meshes = [
    box(-t, -t, -t, W + t, 0, D + t),
    box(-t, H, -t, W + t, H + t, D + t),
    box(-t, 0, -t, W + t, H, 0),
    box(-t, 0, D, W + t, H, D + t),
    box(-t, 0, 0, 0, H, D),
    ...(door ? [box(W, 0, 0, W + t, H, 1.0), box(W, 0, 2.0, W + t, H, D), box(W, 2.1, 1.0, W + t, H, 2.0)] : [box(W, 0, 0, W + t, H, D)]),
  ];
  const grid = gridFor(meshes, { upAxis: "y", cell: h, margin: 2, headroom: 0, maxCells: 1e6 });
  const fraction = volumeFractions(grid, meshes, { rays: raysFor(grid) });
  const solid = occupancy(grid, fraction);
  const at = (a, b, c) => Math.floor((a - grid.origin[0]) / h) + grid.nx * (Math.floor((b - grid.origin[1]) / h) + grid.ny * Math.floor((c - grid.origin[2]) / h));
  const cells = [];
  for (const dx of [-h / 2, h / 2]) for (const dz of [-h / 2, h / 2]) for (let l = 0; l < layers; l += 1) cells.push(at(burnerAt[0] + dx, (l + 0.5) * h, burnerAt[1] + dz));
  return { grid, fraction, solid, contents: { cells: [], masses: [] }, ignition: null, pilot: null, burner: hrr ? { cells, hrr, radiantFraction, fuel } : null, fuels: { contentsFuel: FUEL, ignitionFuel: FUEL }, inside: (x, y, z) => at(x, y, z) };
}

/** The open cells inside the room (not the margin outside its walls). */
function roomCells(sim, scene, { W, D, H, h }) {
  const out = [];
  for (let x = h / 2; x < W; x += h) for (let y = h / 2; y < H; y += h) for (let z = h / 2; z < D; z += h) {
    const c = scene.inside(x, y, z);
    if (sim.kind[c] !== SOLID) out.push(c);
  }
  return out;
}

test("a sealed room in the full solver: the burner stops with oxygen left, every cell it could burn in under its limit; without the switch it burns on", () => {
  const dims = { W: 2, D: 2, H: 2.4, h: 0.3 };
  const horizon = 150;
  const run = (oxygenLimit) => {
    const scene = roomScene({ ...dims, door: false, hrr: [[0, 0], [5, 100e3], [1000, 100e3]], radiantFraction: 0.2 });
    const sim = createSolver(scene, { contentsFuel: FUEL, ignitionFuel: FUEL, oxygenLimit });
    const cells = roomCells(sim, scene, dims);
    const b = sim.burner;
    const Ta = sim.P.ambient;
    // The burner stage runs first in a step, on the state the step starts with. Its own cells and the cells
    // beside them are always within its reach; the whole reach is the most it may try.
    const near = [...b.cells, ...Array.from(b.reach).filter((c, q) => b.reachDist[q] <= 1)];
    const all = [...b.cells, ...b.reach];
    const over = (c) => sim.Y[c * NS + SPECIES.O2] >= oxygenLimitAt(b.limit, sim.T[c], Ta);
    let idle = 0, idleAt = null, idleSteps = 0, burningSteps = 0;
    while (sim.time < horizon - 1e-9) {
      const nearOver = oxygenLimit ? near.some(over) : false, anyOver = oxygenLimit ? all.some(over) : true;
      const offered = sim.time > 0.2;
      step(sim, 0.1);
      if (oxygenLimit && offered) {
        if (b.flameRate > 1) {
          burningSteps += 1;
          assert.ok(anyOver, "fuel burnt only where a cell was at or over its limit");
        } else {
          idleSteps += 1;
          assert.ok(!nearOver, "a step with nothing burnt: every cell of the burner and beside it was under its limit");
        }
      }
      // Stopped: ten steps on end with nothing burnt.
      idle = b.flameRate > 1 ? 0 : idle + 1;
      if (idle >= 10 && idleAt === null && sim.time > 6) idleAt = sim.time;
      if (idleAt !== null && oxygenLimit) break;
    }
    let m = 0, mo = 0;
    for (const c of cells) {
      m += sim.rho[c];
      mo += sim.rho[c] * sim.Y[c * NS + SPECIES.O2];
    }
    return { sim, idleAt, idleSteps, burningSteps, meanO2: mo / m };
  };
  const on = run(1);
  assert.ok(on.idleAt !== null, "with the limit the burner stops");
  assert.ok(on.burningSteps > 100 && on.idleSteps >= 10);
  const b = on.sim.burner;
  assert.ok(on.meanO2 > 0.05 && on.meanO2 < b.limit.yMin, `the room keeps ${on.meanO2} of oxygen`);
  assert.ok(b.pending > 0);
  const off = run(0);
  assert.ok(off.sim.stats.released > 1.2 * on.sim.stats.released, `without the limit ${off.sim.stats.released} J against ${on.sim.stats.released} J`);
  assert.ok(off.meanO2 < 0.6 * on.meanO2, `without the limit the room keeps ${off.meanO2}`);
});

test("with air in excess the heat released is unchanged within 1 %: the burner in a room with an open door", () => {
  const run = (oxygenLimit) => {
    const scene = roomScene({ hrr: [[0, 0], [10, 60e3], [40, 60e3]], radiantFraction: 0.25 });
    const sim = createSolver(scene, { contentsFuel: FUEL, ignitionFuel: FUEL, oxygenLimit });
    while (sim.time < 40 - 1e-9) step(sim, 0.1);
    return sim;
  };
  const on = run(1), off = run(0);
  const table = 0.5 * 60e3 * 10 + 60e3 * 30;
  assert.ok(Math.abs(off.stats.released - table) < 0.01 * table);
  assert.ok(Math.abs(on.stats.released - off.stats.released) < 0.01 * off.stats.released, `${on.stats.released} J against ${off.stats.released} J`);
  assert.ok(Math.abs(on.burner.released - off.burner.released) < 0.01 * off.burner.released);
});
