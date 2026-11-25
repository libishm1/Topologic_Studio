/**
 * The oxygen limit in gas combustion (flamescapes.js oxygenLimit,
 * oxygenLimitOf, oxygenLimitAt; calibration plan 16.61, item 4): FDS's
 * simplest extinction rule with FDS's default constants. The item's own
 * checks: with air in excess the heat released is unchanged within 1 %, and
 * a sealed box of fuel and air stops burning at the limit and keeps the
 * oxygen the formula gives. Both paths that burn gas fuel are checked: the
 * burner's and the fuel vapour's.
 */
import test from "node:test";
import assert from "node:assert/strict";
import { DEFAULTS, FLAME_LIMITS, FREE_BURN_TEMPERATURE, KELVIN, METHANE, NS, SOLID, SPECIES, Y_O2_AIR, burnerStep, createSolver, oxygenLimitAt, oxygenLimitOf, step } from "./flamescapes.js";
import { MATERIAL, gridFor, occupancy, raysFor, volumeFractions } from "./voxelize.js";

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

test("the switch is off by default, and its constants are FDS's defaults", () => {
  assert.equal(DEFAULTS.oxygenLimit, 0);
  assert.deepEqual(FLAME_LIMITS.default, { criticalFlameTemperature: 1427, lowerOxygenLimit: 0.135 });
  assert.deepEqual(FLAME_LIMITS.methane, { criticalFlameTemperature: 1507, lowerOxygenLimit: 0.139 });
  assert.deepEqual(FLAME_LIMITS.heptane, { criticalFlameTemperature: 1497, lowerOxygenLimit: 0.134 });
  assert.equal(FREE_BURN_TEMPERATURE, 873.15);
  // Volume to mass fraction, oxygen in nitrogen: 0.139 x 32 / (0.139 x 32 + 0.861 x 28).
  const m = oxygenLimitOf(METHANE);
  assert.ok(Math.abs(m.Tc - (1507 + KELVIN)) < 1e-9);
  assert.ok(Math.abs(m.yMin - (0.139 * 32) / (0.139 * 32 + 0.861 * 28)) < 1e-12);
  assert.ok(Math.abs(oxygenLimitOf({ fdsFuel: "heptane" }).yMin - (0.134 * 32) / (0.134 * 32 + 0.866 * 28)) < 1e-12);
  assert.ok(Math.abs(oxygenLimitOf(FUEL).Tc - (1427 + KELVIN)) < 1e-9, "an unnamed fuel takes the default");
  assert.ok(Math.abs(oxygenLimitOf({ flameLimit: { criticalFlameTemperature: 1300, lowerOxygenLimit: 0.1 } }).Tc - (1300 + KELVIN)) < 1e-9, "a fuel's own limit");
  // The formula: Y_min at ambient, linear in T, nothing at or above 600 C.
  const Ta = 293.15;
  assert.ok(Math.abs(oxygenLimitAt(m, Ta, Ta) - m.yMin) < 1e-15);
  const T = 600;
  assert.ok(Math.abs(oxygenLimitAt(m, T, Ta) - (m.yMin * (m.Tc - T)) / (m.Tc - Ta)) < 1e-15);
  assert.ok(oxygenLimitAt(m, 873.14, Ta) > 0.09);
  assert.equal(oxygenLimitAt(m, 873.15, Ta), 0);
  assert.equal(oxygenLimitAt(m, 1500, Ta), 0);
});

test("without the switch the solver keeps no limit; with it each fuel and the burner have theirs", () => {
  const scene = roomScene({ hrr: [[0, 1e3]] });
  const off = createSolver(scene, { contentsFuel: FUEL, ignitionFuel: FUEL });
  assert.equal(off.limits, null);
  assert.equal(off.burner.limit, undefined);
  const on = createSolver(scene, { contentsFuel: FUEL, ignitionFuel: FUEL, oxygenLimit: 1 });
  assert.equal(on.limits.length, 2);
  assert.deepEqual(on.burner.limit, oxygenLimitOf(METHANE));
  const hept = createSolver(roomScene({ hrr: [[0, 1e3]], fuel: { heatOfCombustion: 44.6e6, yields: { co2: 3.0, co: 0.008, soot: 0.015 }, fdsFuel: "heptane" } }), { contentsFuel: FUEL, ignitionFuel: FUEL, oxygenLimit: 1 });
  assert.deepEqual(hept.burner.limit, oxygenLimitOf({ fdsFuel: "heptane" }));
});

test("a sealed volume held at one temperature: the burner stops at the limit and the gas keeps the oxygen the formula gives", () => {
  // The burner stage alone on its own eight cells (its reach emptied, so no
  // fuel goes on to fresh cells), each cell's gas held at T0 as if its heat
  // were taken away: the cells are a sealed, well-mixed volume of fuel and air.
  const run = (T0, oxygenLimit) => {
    const scene = roomScene({ h: 0.5, door: false, hrr: [[0, 20e3]], radiantFraction: 0 });
    const sim = createSolver(scene, { contentsFuel: FUEL, ignitionFuel: FUEL, oxygenLimit });
    const b = sim.burner;
    b.reach = new Int32Array(0);
    b.reachDist = new Int32Array(0);
    const dt = 0.5;
    let stoppedAt = null;
    for (let s = 0; s < 2000 && stoppedAt === null; s += 1) {
      for (const c of b.cells) sim.T[c] = T0;
      burnerStep(sim, dt);
      sim.time += dt;
      // Under 1 W is the round-off of the heat that waits, not a flame.
      if (!(b.flameRate > 1)) stoppedAt = sim.time;
    }
    return { sim, b, stoppedAt, o2: Array.from(b.cells, (c) => sim.Y[c * NS + SPECIES.O2]) };
  };
  const lim = oxygenLimitOf(METHANE);
  // One step burns 10 kJ over eight cells of 0.125 m3: about 0.0007 of each cell's mass as oxygen.
  const slack = 0.0012;
  for (const T0 of [293.15, 573.15, 800]) {
    const { stoppedAt, o2, b } = run(T0, 1);
    const formula = oxygenLimitAt(lim, T0, 293.15);
    assert.ok(stoppedAt !== null, `at ${T0} K the burner stops`);
    for (const y of o2) assert.ok(y < formula && y > formula - slack, `at ${T0} K a cell keeps ${y}, the formula gives ${formula}`);
    assert.ok(b.pending > 0, "the fuel that may not burn waits");
  }
  // The formula's values, written out: 0.1558 in ambient gas, 0.1265 at 300 C.
  assert.ok(Math.abs(oxygenLimitAt(lim, 293.15, 293.15) - 0.1558) < 1e-4);
  assert.ok(Math.abs(oxygenLimitAt(lim, 573.15, 293.15) - 0.1265) < 1e-4);
  // At or above 600 C the gas burns freely: the oxygen is used up, as without the switch.
  const hot = run(900, 1), hotOff = run(900, 0);
  assert.ok(hot.stoppedAt !== null && hot.stoppedAt === hotOff.stoppedAt);
  assert.deepEqual(hot.o2, hotOff.o2);
  for (const y of hot.o2) assert.ok(y < slack, `free burning leaves ${y}`);
  // Without the switch ambient gas burns to the end as well.
  const cold = run(293.15, 0);
  for (const y of cold.o2) assert.ok(y < slack, `without the limit ${y} is left`);
});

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

test("fuel vapour: no burning under the limit, the same burning over it, free burning at or above 600 C", () => {
  // A sealed room whose gas holds fuel vapour at one temperature and one oxygen fraction; one step of the whole solver.
  const dims = { W: 2, D: 2, H: 2.4, h: 0.3 };
  const run = (T0, yO, oxygenLimit) => {
    const scene = roomScene({ ...dims, door: false });
    const sim = createSolver(scene, { contentsFuel: FUEL, ignitionFuel: FUEL, oxygenLimit });
    for (const c of roomCells(sim, scene, dims)) {
      sim.T[c] = T0;
      sim.Y[c * NS + SPECIES.FUEL] = 0.02;
      sim.Y[c * NS + SPECIES.O2] = yO;
      sim.rho[c] = (sim.rho0 * sim.P.ambient) / T0;
    }
    step(sim, 0.05);
    return sim.stats.burnt;
  };
  const lim = oxygenLimitOf(FUEL);
  const at800 = oxygenLimitAt(lim, 800, 293.15);
  assert.ok(at800 > 0.09 && at800 < 0.1, `the default fuel's limit at 800 K is ${at800}`);
  // Under the limit: burning without the switch, none with it.
  assert.ok(run(800, 0.08, 0) > 0);
  assert.equal(run(800, 0.08, 1), 0);
  // Over the limit: the same with and without.
  const over = run(800, 0.12, 0);
  assert.ok(over > 0);
  assert.equal(run(800, 0.12, 1), over);
  // At or above 600 C: free burning whatever the oxygen.
  const free = run(900, 0.02, 0);
  assert.ok(free > 0);
  assert.equal(run(900, 0.02, 1), free);
  assert.ok(Y_O2_AIR > lim.yMin, "air is over every limit");
});
