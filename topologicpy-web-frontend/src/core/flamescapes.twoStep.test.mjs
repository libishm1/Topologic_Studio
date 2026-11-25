/**
 * CO in two steps (flamescapes.js twoStepCO, twoStepOf; calibration plan
 * 16.61, item 5): the method of FDS's two-reaction simple chemistry. The
 * item's own checks: with air in excess the final CO and soot are the
 * fuel's yields within 1 %, and the heat released is unchanged within 1 %;
 * carbon, oxygen and energy close; with no oxygen left for the second step
 * the CO equals the first step's. Both paths that burn gas fuel are
 * checked: the burner's and the fuel vapour's.
 */
import test from "node:test";
import assert from "node:assert/strict";
import { DEFAULTS, FUEL_CARBON_TO_CO, HEAT_CO, HEAT_SOOT, METHANE, NI, NS, SOLID, SPECIES, burnerEnergy, burnerStep, changeGas, createSolver, deposition, gasDensity, mixtureCp, step, stoichiometry, twoStepOf } from "./flamescapes.js";
import { MATERIAL, gridFor, occupancy, raysFor, volumeFractions } from "./voxelize.js";
import { FIRE_CLASSES, FIRE_CLASS_KEYS } from "./fireClasses.js";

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

test("the switch is off by default; two thirds of the carbon to CO is FDS's default; step 2's heats are the enthalpies of formation", () => {
  assert.equal(DEFAULTS.twoStepCO, 0);
  assert.equal(FUEL_CARBON_TO_CO, 2 / 3);
  assert.ok(Math.abs(HEAT_CO - 283.0e3 / 0.028) < 1e-6);
  assert.ok(Math.abs(HEAT_SOOT - 393.5e3 / 0.012) < 1e-6);
  const scene = roomScene({ hrr: [[0, 1e3]] });
  const off = createSolver(scene, { contentsFuel: FUEL, ignitionFuel: FUEL });
  assert.equal(off.Yi, null);
  assert.equal(off.two, null);
  assert.equal(off.burner.two, undefined);
  assert.equal("stepTwoHeat" in off.stats, false);
  const on = createSolver(scene, { contentsFuel: FUEL, ignitionFuel: FUEL, twoStepCO: 1 });
  assert.equal(on.Yi.length, on.N * NI);
  assert.equal(on.two.length, 2);
  assert.deepEqual(on.burner.two, twoStepOf(stoichiometry(METHANE)));
});

test("a fuel's two steps: two thirds of its carbon to CO and a third to soot, all its water in step 1; mass, carbon, oxygen and heat close step by step and in sum", () => {
  const fuels = [["methane", METHANE], ["heptane", HEPTANE], ["the test fuel", FUEL], ...FIRE_CLASS_KEYS.map((k) => [`class ${k}`, FIRE_CLASSES[k].fuel])];
  for (const [name, fuel] of fuels) {
    const st = stoichiometry(fuel), two = twoStepOf(st);
    const carbon = (st.co2 * 12) / 44 + (st.co * 12) / 28 + st.soot;
    const tol = 1e-12 * (1 + st.o2);
    // Step 1's products: CO, soot, the fuel's water (and a metal's ash); no CO2.
    assert.ok(Math.abs((two.co * 12) / 28 - (2 / 3) * carbon) < tol, `${name}: two thirds of the carbon is CO`);
    assert.ok(Math.abs(two.soot - carbon / 3) < tol, `${name}: a third is soot`);
    assert.ok(Math.abs(1 + two.o2 - (two.co + two.soot + st.h2o + st.ash)) < tol, `${name}: step 1's mass`);
    // Step 2: the CO and soot beyond the final yields burn to exactly the fuel's CO2.
    assert.ok(Math.abs(two.xco - (two.co - st.co)) < tol && Math.abs(two.xsoot - (two.soot - st.soot)) < tol, `${name}: the intermediate parts`);
    const o2b = (16 / 28) * two.xco + (32 / 12) * two.xsoot;
    assert.ok(Math.abs((44 / 28) * two.xco + (44 / 12) * two.xsoot - st.co2) < tol, `${name}: step 2's CO2 is the fuel's`);
    assert.ok(Math.abs(two.xco + two.xsoot + o2b - st.co2) < tol, `${name}: step 2's mass`);
    assert.ok(Math.abs((two.xco * 12) / 28 + two.xsoot - (st.co2 * 12) / 44) < tol, `${name}: step 2's carbon`);
    // The two steps together are the one step: oxygen and heat.
    assert.ok(Math.abs(two.o2 + o2b - st.o2) < tol, `${name}: the oxygen sums to the fuel's`);
    assert.ok(two.o2 >= 0);
    assert.ok(Math.abs(two.heat + HEAT_CO * two.xco + HEAT_SOOT * two.xsoot - st.heat) < 1e-9 * st.heat, `${name}: the heats sum to the fuel's`);
  }
  // Methane, written out: 0.742 kg of carbon per kg; 1.154 kg CO and 0.247 kg soot in step 1.
  const m = twoStepOf(stoichiometry(METHANE));
  assert.ok(Math.abs(m.co - 1.154) < 1e-3 && Math.abs(m.soot - 0.2473) < 1e-4);
  // A fuel whose final soot is more than a third of its carbon cannot be burnt this way.
  assert.throws(() => twoStepOf(stoichiometry({ heatOfCombustion: 30e6, yields: { co2: 1.0, co: 0, soot: 0.4 } })), /step 1/);
});

test("changeGas keeps the intermediate products' mass, and deposition takes the awaiting soot in the soot's own share", () => {
  const scene = roomScene({ door: false });
  const sim = createSolver(scene, { contentsFuel: FUEL, ignitionFuel: FUEL, twoStepCO: 1 });
  const cells = roomCells(sim, scene);
  const c = cells[0]; // beside the floor and two walls
  sim.Y[c * NS + SPECIES.CO] = 0.02;
  sim.Y[c * NS + SPECIES.SOOT] = 0.01;
  sim.Yi[c * NI] = 0.015;
  sim.Yi[c * NI + 1] = 0.004;
  const before = masses(sim, [c]);
  const d = new Float64Array(NS);
  d[SPECIES.H2O] = 0.01;
  changeGas(sim, c, d);
  const after = masses(sim, [c]);
  near(after.gas, before.gas + 0.01, 1e-6, "the cell's mass");
  near(after.xco, before.xco, 1e-6, "the awaiting CO");
  near(after.xsoot, before.xsoot, 1e-6, "the awaiting soot");
  // Deposition on the cold surfaces beside a hot cell: soot and awaiting soot fall by the same share.
  sim.T[c] = 800;
  for (let s = 0; s < 50; s += 1) deposition(sim, 0.1);
  const dep = masses(sim, [c]);
  assert.ok(dep.soot < 0.999 * after.soot, "soot deposited");
  near(dep.xsoot / after.xsoot, dep.soot / after.soot, 1e-5, "the awaiting soot's share left");
  near(dep.xco, after.xco, 1e-6, "the awaiting CO stays");
});

test("no oxygen left for the second step: the CO is the first step's, with its soot and water, no CO2, and step 1's heat (the burner)", () => {
  // The burner stage alone on its own cells, offered far more fuel in one step than their oxygen can take through step 1.
  const scene = roomScene({ h: 0.5, door: false, hrr: [[0, 1e9]], radiantFraction: 0, fuel: HEPTANE });
  const sim = createSolver(scene, { contentsFuel: FUEL, ignitionFuel: FUEL, twoStepCO: 1 });
  const b = sim.burner;
  b.reach = new Int32Array(0);
  b.reachDist = new Int32Array(0);
  const cells = Array.from(b.cells);
  const m0 = masses(sim, cells);
  burnerStep(sim, 0.5);
  const m = masses(sim, cells);
  const two = b.two, st = b.stoich;
  const burnt = m0.o2 / two.o2; // all the oxygen went to step 1
  assert.ok(m.o2 < 1e-6 * m0.o2, "no oxygen is left");
  near(m.co, two.co * burnt, 1e-5, "CO is step 1's");
  near(m.soot, two.soot * burnt, 1e-5, "soot is step 1's");
  near(m.h2o, st.h2o * burnt, 1e-5, "water is the fuel's");
  assert.ok(m.co2 < 1e-9, "no CO2 without step 2");
  near(m.xco, two.xco * burnt, 1e-5, "the CO awaiting step 2");
  near(m.xsoot, two.xsoot * burnt, 1e-5, "the soot awaiting step 2");
  near(sim.stats.released, two.heat * burnt, 1e-6, "the heat is step 1's");
  assert.equal(sim.stats.stepTwoHeat, 0);
  // Two thirds of the carbon that burnt is in the CO.
  near((m.co * 12) / 28, (2 / 3) * burnt * ((st.co2 * 12) / 44 + (st.co * 12) / 28 + st.soot), 1e-5, "two thirds of the fuel's carbon");
  near(b.pending, 1e9 * 0.5 - burnt * st.heat, 1e-9, "the fuel that found no oxygen waits with its whole heat");
});

test("with air in excess the burner's fuel burns to the fuel's own CO, soot and CO2, with its own oxygen and heat (within 1 %); in the cell both steps are done at once", () => {
  // One burner step in fresh air: the cell's species are those of the one step, to round-off.
  const one = (twoStepCO) => {
    const scene = roomScene({ h: 0.5, door: false, hrr: [[0, 20e3]], radiantFraction: 0.3, fuel: HEPTANE });
    const sim = createSolver(scene, { contentsFuel: FUEL, ignitionFuel: FUEL, twoStepCO });
    burnerStep(sim, 0.5);
    return { sim, m: masses(sim, Array.from(sim.burner.cells)) };
  };
  const a = one(1), o = one(0);
  for (const k of ["o2", "co2", "co", "soot", "h2o"]) near(a.m[k], o.m[k], 1e-5, `one step, ${k}`);
  near(a.sim.stats.released, o.sim.stats.released, 1e-6, "one step, the heat");
  near(a.sim.burner.convective, o.sim.burner.convective, 1e-6, "one step, the convective part");
  assert.ok(a.m.xco < 1e-9 * a.m.co + 1e-15 && a.m.xsoot < 1e-9 * a.m.soot + 1e-15, "nothing awaits step 2");
  for (const c of a.sim.burner.cells) near(a.sim.T[c], o.sim.T[c], 1e-5, "one step, the cell's temperature");
});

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

test("carbon, oxygen and energy close: the burner stage alone on a sealed volume, to the end of its oxygen", (t) => {
  // The burner's eight cells with its reach emptied: each step some fuel does step 1, and step 2 takes the oxygen left
  // in the cell, until no oxygen is left and the fuel waits. Nothing moves, so every kg is the reactions' own.
  // No radiant part: the burner's rays would be absorbed by the soot of its own cells.
  const scene = roomScene({ h: 0.5, door: false, hrr: [[0, 2e6]], radiantFraction: 0, fuel: HEPTANE });
  const sim = createSolver(scene, { contentsFuel: FUEL, ignitionFuel: FUEL, twoStepCO: 1 });
  const b = sim.burner, two = b.two, st = b.stoich;
  b.reach = new Int32Array(0);
  b.reachDist = new Int32Array(0);
  const cells = Array.from(b.cells);
  const m0 = masses(sim, cells);
  const Ta = sim.P.ambient;
  const dt = 0.5;
  for (let s = 0; s < 40; s += 1) {
    burnerStep(sim, dt);
    sim.time += dt;
  }
  const m = masses(sim, cells);
  const fuelKg = (burnerEnergy(b, sim.time) - b.pending) / st.heat;
  const carbon = (st.co2 * 12) / 44 + (st.co * 12) / 28 + st.soot;
  const dco = two.co * fuelKg - m.co, dsoot = two.soot * fuelKg - m.soot; // burnt by step 2
  t.diagnostic(`fuel through step 1 ${fuelKg.toExponential(4)} kg; CO ${(m.co / fuelKg).toFixed(4)} kg per kg of fuel (final yield ${st.co}, step 1 ${two.co.toFixed(4)}); step 2 burnt ${((dco / (two.xco * fuelKg)) * 100).toFixed(1)} % of its CO`);
  assert.ok(m.o2 < 1e-4 * m0.o2 && b.pending > 0, "the oxygen is used up and fuel waits");
  assert.ok(dco > 0.2 * two.xco * fuelKg && dco < 0.99 * two.xco * fuelKg, "step 2 burnt a part of the intermediate products");
  near(m.gas - m0.gas, fuelKg, 1e-4, "mass: the gas gained the fuel");
  near((m.co2 * 12) / 44 + (m.co * 12) / 28 + m.soot, carbon * fuelKg, 1e-4, "carbon");
  near(m0.o2 - m.o2, two.o2 * fuelKg + (16 / 28) * dco + (32 / 12) * dsoot, 1e-4, "oxygen");
  near(m.co2, (44 / 28) * dco + (44 / 12) * dsoot, 1e-4, "step 2's CO2");
  near(m.h2o, st.h2o * fuelKg, 1e-4, "water");
  near(sim.stats.sootOxidised, dsoot, 1e-4, "the soot step 2 burnt");
  near(m.xco, m.co - st.co * fuelKg, 1e-4, "the CO awaiting step 2 is the CO beyond the final yield");
  near(m.xsoot, m.soot - st.soot * fuelKg, 1e-4, "the soot awaiting step 2 is the soot beyond the final yield");
  // Energy: the heat released is the fuel's whole heat less what the awaiting CO and soot still hold,
  // and all of it is in the gas (the fuel enters at ambient temperature).
  near(sim.stats.released, st.heat * fuelKg - HEAT_CO * m.xco - HEAT_SOOT * m.xsoot, 1e-4, "energy");
  near(sim.stats.released, two.heat * fuelKg + sim.stats.stepTwoHeat, 1e-9, "the two steps' heats");
  let excess = 0;
  for (const c of cells) excess += sim.rho[c] * sim.V * mixtureCp(sim.Y, c * NS) * (sim.T[c] - Ta);
  near(excess, sim.stats.released, 1e-3, "the gas holds the heat");
});

test("carbon, oxygen and energy close: fuel vapour in a sealed room short of oxygen, the whole solver (step 1 and the mixing-limited step 2)", (t) => {
  // The room's gas is uniform (10 % vapour, 10 % oxygen, 1500 K), so the transport moves like into like and
  // every kg is the reactions' own. Step 1 needs 0.074 of oxygen and step 2 another 0.060: step 2 runs short.
  const scene = roomScene({ W: 2, D: 2, door: false });
  const sim = createSolver(scene, { contentsFuel: FUEL, ignitionFuel: FUEL, twoStepCO: 1, leakage: [], sootDeposition: 0 });
  const cells = roomCells(sim, scene);
  for (const c of cells) {
    sim.T[c] = 1500;
    sim.Y[c * NS + SPECIES.FUEL] = 0.1;
    sim.Y[c * NS + SPECIES.O2] = 0.1;
    sim.rho[c] = gasDensity(1500, sim.Y, c * NS);
  }
  const m0 = masses(sim, cells);
  while (sim.time < 10 - 1e-9) step(sim, 0.05);
  const m = masses(sim, cells);
  const st = sim.stoich[0], two = sim.two[0];
  const fuelKg = m0.fuel - m.fuel;
  const carbon = (st.co2 * 12) / 44 + (st.co * 12) / 28 + st.soot;
  const dco = two.co * fuelKg - m.co, dsoot = two.soot * fuelKg - m.soot;
  t.diagnostic(`vapour burnt ${fuelKg.toFixed(4)} of ${m0.fuel.toFixed(4)} kg; oxygen left ${((m.o2 / m0.o2) * 100).toFixed(2)} %; CO ${(m.co / fuelKg).toFixed(4)} kg per kg (final yield ${st.co}, step 1 ${two.co.toFixed(4)}); step 2 burnt ${((dco / (two.xco * fuelKg)) * 100).toFixed(1)} % of its CO`);
  assert.ok(fuelKg > 0.99 * m0.fuel, "the vapour did step 1");
  assert.ok(m.o2 < 0.01 * m0.o2, "the oxygen is used up");
  assert.ok(dco > 0.2 * two.xco * fuelKg && dco < 0.8 * two.xco * fuelKg, "step 2 burnt a part of the intermediate products");
  near(sim.stats.burnt, fuelKg, 0.01, "the fuel the solver counts as burnt");
  near(m.gas, m0.gas, 0.01, "mass");
  near((m.co2 * 12) / 44 + (m.co * 12) / 28 + m.soot, carbon * fuelKg, 0.01, "carbon");
  near(m0.o2 - m.o2, two.o2 * fuelKg + (16 / 28) * dco + (32 / 12) * dsoot, 0.01, "oxygen");
  near(m.xco, m.co - st.co * fuelKg, 0.01, "the CO awaiting step 2");
  near(m.xsoot, m.soot - st.soot * fuelKg, 0.01, "the soot awaiting step 2");
  near(sim.stats.released, st.heat * fuelKg - HEAT_CO * m.xco - HEAT_SOOT * m.xsoot, 0.01, "energy");
  near(sim.stats.released, two.heat * sim.stats.burnt + sim.stats.stepTwoHeat, 1e-6, "the two steps' heats");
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

test("with the oxygen limit on as well, step 2 stops under the limit", () => {
  const run = (oxygenLimit) => {
    const scene = roomScene({ W: 2, D: 2, door: false });
    const sim = createSolver(scene, { contentsFuel: FUEL, ignitionFuel: FUEL, twoStepCO: 1, oxygenLimit });
    for (const c of roomCells(sim, scene)) {
      sim.T[c] = 400;
      sim.Y[c * NS + SPECIES.O2] = 0.08;
      sim.Y[c * NS + SPECIES.CO] = 0.02;
      sim.Yi[c * NI] = 0.02;
      sim.rho[c] = (sim.rho0 * sim.P.ambient) / 400;
    }
    step(sim, 0.05);
    return sim.stats.stepTwoHeat;
  };
  assert.ok(run(0) > 0);
  assert.equal(run(1), 0);
});
