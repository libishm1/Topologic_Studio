/**
 * CO in two steps (calibration plan 16.61, item 5): the item's three checks
 * that run the whole solver for many steps of a room, moved out of
 * src/core/flamescapes.twoStep.test.mjs unchanged so that npm test stays
 * fast. Run by hand: node --test tools/chemistry-checks/*.test.mjs (about
 * 14 s with the oxygen limit's two). The helpers are that file's.
 */
import test from "node:test";
import assert from "node:assert/strict";
import { NI, NS, SOLID, SPECIES, burnerEnergy, createSolver, gasDensity, step } from "../../topologicpy-web-frontend/src/core/flamescapes.js";
import { MATERIAL, gridFor, occupancy, raysFor, volumeFractions } from "../../topologicpy-web-frontend/src/core/voxelize.js";

function box(x0, y0, z0, x1, y1, z1, material = MATERIAL.STONE) {
  const p = [x0, y0, z0, x1, y0, z0, x1, y1, z0, x0, y1, z0, x0, y0, z1, x1, y0, z1, x1, y1, z1, x0, y1, z1];
  const f = [0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4, 2, 3, 7, 2, 7, 6, 1, 2, 6, 1, 6, 5, 0, 4, 7, 0, 7, 3];
  return { positions: Float32Array.from(p), indices: Uint32Array.from(f), material };
}

const FUEL = { heatOfCombustion: 17.5e6, yields: { co2: 1.27, co: 0.004, soot: 0.015 }, embers: false, ignitionTemperature: 300 };
/** Heptane as the validation suite burns it: its CO2 by the carbon balance of C7H16 with these CO and soot yields. */
const HEPTANE = { heatOfCombustion: 44.6e6, yields: { co2: +((0.8391 - 0.0149 - (0.008 * 12.011) / 28.01) * (44.01 / 12.011)).toFixed(4), co: 0.008, soot: 0.0149 }, embers: false, ignitionTemperature: 300 };

/** A W x D x H room, y up, cells of h, walls one cell thick, a door in the x = W wall when `door`; the burner's cells over its middle. */
function roomScene({ W = 4, D = 3, H = 2.4, h = 0.3, door = true, layers = 2, hrr, radiantFraction, fuel } = {}) {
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
  for (const dx of [-h / 2, h / 2]) for (const dz of [-h / 2, h / 2]) for (let l = 0; l < layers; l += 1) cells.push(at(W / 2 + dx, (l + 0.5) * h, D / 2 + dz));
  return { grid, fraction, solid, contents: { cells: [], masses: [] }, ignition: null, pilot: null, burner: hrr ? { cells, hrr, radiantFraction, fuel } : null, fuels: { contentsFuel: FUEL, ignitionFuel: FUEL }, inside: at, dims: { W, D, H, h } };
}

/** The open cells inside the room (not the margin outside its walls). */
function roomCells(sim, scene) {
  const { W, D, H, h } = scene.dims;
  const out = [];
  for (let x = h / 2; x < W; x += h) for (let y = h / 2; y < H; y += h) for (let z = h / 2; z < D; z += h) {
    const c = scene.inside(x, y, z);
    if (sim.kind[c] !== SOLID) out.push(c);
  }
  return out;
}

/** The kg of each species, and of the intermediate products' two parts, in `cells`. */
function masses(sim, cells) {
  const m = { fuel: 0, o2: 0, co2: 0, h2o: 0, soot: 0, co: 0, xco: 0, xsoot: 0, gas: 0 };
  for (const c of cells) {
    const g = sim.rho[c] * sim.V;
    m.gas += g;
    m.fuel += g * sim.Y[c * NS + SPECIES.FUEL];
    m.o2 += g * sim.Y[c * NS + SPECIES.O2];
    m.co2 += g * sim.Y[c * NS + SPECIES.CO2];
    m.h2o += g * sim.Y[c * NS + SPECIES.H2O];
    m.soot += g * sim.Y[c * NS + SPECIES.SOOT];
    m.co += g * sim.Y[c * NS + SPECIES.CO];
    if (sim.Yi) {
      m.xco += g * sim.Yi[c * NI];
      m.xsoot += g * sim.Yi[c * NI + 1];
    }
  }
  return m;
}

const near = (a, b, rel, what) => assert.ok(Math.abs(a - b) <= rel * Math.abs(b), `${what}: ${a} against ${b} (${((a / b - 1) * 100).toFixed(3)} %)`);

test("with air in excess in the full solver: a sealed room and a small fire, the final CO, soot, CO2, oxygen and heat are the one step's within 1 %", () => {
  // 30 kW of heptane for 30 s in 28.8 m3 of air, then 10 s for the intermediate products to burn out.
  const run = (twoStepCO) => {
    const scene = roomScene({ door: false, hrr: [[0, 0], [5, 30e3], [30, 30e3], [30.1, 0]], radiantFraction: 0.3, fuel: HEPTANE });
    // No leak (an empty list: the solver's default construction leak would let gas out of the room).
    const sim = createSolver(scene, { contentsFuel: FUEL, ignitionFuel: FUEL, twoStepCO, leakage: [] });
    const cells = roomCells(sim, scene);
    const m0 = masses(sim, cells);
    while (sim.time < 40 - 1e-9) step(sim, 0.1);
    return { sim, m0, m: masses(sim, cells) };
  };
  const a = run(1), o = run(0);
  const fuelKg = (burnerEnergy(o.sim.burner, 40) - o.sim.burner.pending) / HEPTANE.heatOfCombustion;
  // The one step, against the fuel's yields (soot: in the gas and on the surfaces).
  near(o.m.co, HEPTANE.yields.co * fuelKg, 0.01, "one step, CO");
  near(o.m.soot + o.sim.stats.sootDeposited, HEPTANE.yields.soot * fuelKg, 0.01, "one step, soot");
  // Two steps against the one step.
  near(a.m.co, o.m.co, 0.01, "CO");
  near(a.m.soot + a.sim.stats.sootDeposited, o.m.soot + o.sim.stats.sootDeposited, 0.01, "soot");
  near(a.m.co2, o.m.co2, 0.01, "CO2");
  near(a.m0.o2 - a.m.o2, o.m0.o2 - o.m.o2, 0.01, "oxygen consumed");
  near(a.sim.stats.released, o.sim.stats.released, 0.01, "heat released");
  assert.ok(a.m.xco < 0.01 * a.m.co && a.m.xsoot < 0.01 * a.m.soot, `little awaits step 2: ${a.m.xco} kg CO, ${a.m.xsoot} kg soot`);
  // What the burner's rays carried: its own radiant part and step 2's away from its cells; together the radiant fraction of the heat.
  const b = a.sim.burner;
  near(b.radiant + b.lateRadiated + b.lateRadiant, 0.3 * a.sim.stats.released, 0.01, "the radiant part of the heat");
});

test("a sealed room where the burner runs out of oxygen, the whole solver: two steps close carbon and oxygen as the one step does, and leave more CO", (t) => {
  // 400 kW of heptane in 9.6 m3 of air for 120 s: more fuel than the room's oxygen can burn (about 35 MJ). No leak and
  // no deposition. The solver's transport does not keep each species' mass in so hot a sealed room (the one step
  // loses carbon too), so the two steps are set beside the one step, not beside zero.
  const run = (twoStepCO) => {
    const scene = roomScene({ W: 2, D: 2, door: false, hrr: [[0, 0], [5, 400e3], [1000, 400e3]], radiantFraction: 0.3, fuel: HEPTANE });
    const sim = createSolver(scene, { contentsFuel: FUEL, ignitionFuel: FUEL, twoStepCO, sootDeposition: 0, leakage: [] });
    const cells = roomCells(sim, scene);
    const m0 = masses(sim, cells);
    while (sim.time < 120 - 1e-9) step(sim, 0.1);
    const m = masses(sim, cells);
    const b = sim.burner, st = b.stoich;
    const fuelKg = (burnerEnergy(b, sim.time) - b.pending) / st.heat;
    const carbon = (st.co2 * 12) / 44 + (st.co * 12) / 28 + st.soot;
    return { sim, m0, m, fuelKg, carbonResidual: ((m.co2 * 12) / 44 + (m.co * 12) / 28 + m.soot) / (carbon * fuelKg) - 1 };
  };
  const a = run(1), o = run(0);
  const st = a.sim.burner.stoich, two = a.sim.burner.two;
  t.diagnostic(`carbon residual: two steps ${(a.carbonResidual * 100).toFixed(2)} %, one step ${(o.carbonResidual * 100).toFixed(2)} %`);
  t.diagnostic(`CO per kg of fuel: two steps ${(a.m.co / a.fuelKg).toFixed(4)}, one step ${(o.m.co / o.fuelKg).toFixed(4)} (final yield ${st.co}); oxygen left ${(a.m.o2 / a.m.gas).toFixed(4)} and ${(o.m.o2 / o.m.gas).toFixed(4)}`);
  assert.ok(Math.abs(a.carbonResidual - o.carbonResidual) < 0.005, "carbon closes as with one step (within half a point)");
  near(a.m0.o2 - a.m.o2, o.m0.o2 - o.m.o2, 0.01, "the oxygen used");
  assert.ok(a.m.co > 1.2 * o.m.co, "more CO than the one step leaves");
  // Energy: what the two steps gave, and no more than complete combustion of the fuel that did step 1.
  near(a.sim.stats.released, two.heat * a.fuelKg + a.sim.stats.stepTwoHeat, 1e-6, "the two steps' heats");
  assert.ok(a.sim.stats.released <= st.heat * a.fuelKg * (1 + 1e-9));
  const b = a.sim.burner;
  near(b.radiant + b.lateRadiated + b.lateRadiant, 0.3 * a.sim.stats.released, 0.01, "the radiant part of the heat");
});

test("fuel vapour in two steps: with air in excess the one step's CO, soot, CO2 and heat within 1 %; with no oxygen for step 2 the CO is step 1's", () => {
  // A sealed room whose gas holds hot fuel vapour; the whole solver.
  const run = (yF, yO, seconds, twoStepCO, T0 = 1100) => {
    const scene = roomScene({ W: 2, D: 2, door: false });
    // No leak, and no deposition: soot that settles on a wall while it awaits step 2 stays soot, which the one step has not.
    const sim = createSolver(scene, { contentsFuel: FUEL, ignitionFuel: FUEL, twoStepCO, leakage: [], sootDeposition: 0 });
    const cells = roomCells(sim, scene);
    for (const c of cells) {
      sim.T[c] = T0;
      sim.Y[c * NS + SPECIES.FUEL] = yF;
      sim.Y[c * NS + SPECIES.O2] = yO;
      sim.rho[c] = gasDensity(T0, sim.Y, c * NS);
    }
    const m0 = masses(sim, cells);
    while (sim.time < seconds - 1e-9) step(sim, 0.05);
    return { sim, m0, m: masses(sim, cells) };
  };
  // Air in excess: 1 % of fuel vapour in air, 10 s.
  const a = run(0.01, 0.232, 10, 1), o = run(0.01, 0.232, 10, 0);
  assert.ok(o.m.fuel < 1e-3 * o.m0.fuel && a.m.fuel < 1e-3 * a.m0.fuel, "the vapour burnt");
  near(a.sim.stats.burnt, o.sim.stats.burnt, 0.01, "fuel burnt");
  near(a.m.co, o.m.co, 0.01, "CO");
  near(a.m.soot, o.m.soot, 0.01, "soot");
  near(a.m.co2, o.m.co2, 0.01, "CO2");
  near(a.sim.stats.released, o.sim.stats.released, 0.01, "heat released");
  // No oxygen for step 2: a little oxygen and more vapour than it can take through step 1, hot enough that
  // step 1 takes it all in one step.
  const s = run(0.002, 0.001, 0.05, 1, 2000);
  const two = s.sim.two[0];
  assert.ok(s.m.o2 < 1e-4 * s.m0.o2, "no oxygen is left");
  near(s.sim.stats.burnt, s.m0.o2 / two.o2, 1e-3, "the fuel that step 1 burnt");
  near(s.m.co, two.co * s.sim.stats.burnt, 1e-3, "CO is step 1's");
  assert.ok(s.m.co2 < 1e-6 * s.m.co, "no CO2 without step 2");
  near(s.sim.stats.released, two.heat * s.sim.stats.burnt, 1e-6, "the heat is step 1's");
});
