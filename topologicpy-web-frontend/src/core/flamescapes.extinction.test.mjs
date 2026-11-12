/**
 * The flame put out where it cannot burn (calibration plan 13.9, item 6):
 * FDS's extinction model 2 with FDS's critical flame temperatures (FDS
 * master 5f8f194, fire.f90 EXTINCT_2, data.f90). The check it names, with no
 * measured data, fixed before the first run: a sealed box on 0.25 m cells,
 * its walls the domain's outermost cells (thick stone, the walls' default
 * convection), no radiation; a 20 kW methane burner with no radiant fraction
 * spread evenly over every open cell (its fuel meets the box's own gas); the
 * box read at the first step whose burnt heat is below 1 % of the burner's:
 * its O2 by volume against the analytic value, the O2 at which a kilogram of
 * methane entering at ambient into the gas of the cells that burned last
 * (their mean temperature, the box's diluent) releases just the heat that
 * brings its products, its consumed air and its share of the diluent to
 * methane's critical flame temperature, 1507 C; within 0.5 % O2 by volume.
 */
import test from "node:test";
import assert from "node:assert/strict";
import { DEFAULTS, METHANE, MOLAR, NS, SOLID, SPECIES, createSolver, criticalFlameTemperature, flameSustained, step, stoichiometry } from "./flamescapes.js";
import { MATERIALS } from "./voxelize.js";

const TA = DEFAULTS.ambient;
const DT = DEFAULTS.dt;
const FUEL = { heatOfCombustion: 17.5e6, yields: { co2: 1.27, co: 0.004, soot: 0.015 }, embers: false, ignitionTemperature: 300 };
// The solver's specific heats (fuel, O2, CO2, H2O, soot, CO; nitrogen), J/(kg K).
const CP = [2200, 918, 844, 1864, 710, 1040], CP_N2 = 1040, Y_AIR = 0.232;

/** The O2 mass fraction below which a kilogram of fuel (stoichiometry st) entering at Tfuel cannot bring its products to st.cft in gas at T whose diluent (all but its air) holds D J/(K kg of gas). */
function criticalOxygen(st, T, Tfuel, D) {
  const formed = st.co2 * CP[2] + st.co * CP[5] + st.soot * CP[4] + st.h2o * CP[3];
  const nitrogen = st.o2 * (1 / Y_AIR - 1) * CP_N2;
  const spare = st.heat - CP[0] * (T - Tfuel) - (formed + nitrogen) * (st.cft - T);
  // The diluent's share per kg of fuel is (st.o2 / Y_O2) D: the critical Y_O2 makes the spare heat exactly bring it to st.cft.
  return (st.o2 * D * (st.cft - T)) / spare;
}

/** A cell's diluent heat capacity per kg of its gas: its species but O2, and its nitrogen beyond its air's. */
function diluent(Y, o) {
  let d = 0, rest = 1;
  for (let q = 0; q < NS; q += 1) {
    rest -= Y[o + q];
    if (q !== SPECIES.O2) d += Y[o + q] * CP[q];
  }
  return d + Math.max(0, rest - Y[o + SPECIES.O2] * (1 / Y_AIR - 1)) * CP_N2;
}

/** Moles of O2 over moles of gas. */
function oxygenByVolume(Y, o) {
  let n = 0, rest = 1;
  for (let q = 0; q < NS; q += 1) {
    n += Y[o + q] / MOLAR[q];
    rest -= Y[o + q];
  }
  n += Math.max(0, rest) / 0.028;
  return Y[o + SPECIES.O2] / MOLAR[SPECIES.O2] / n;
}

function shellBox([nx, ny, nz], h, scene, options) {
  const N = nx * ny * nz;
  const grid = { nx, ny, nz, h, origin: [0, 0, 0], axes: [0, 1, 2], upAxis: "y", cells: N };
  const fraction = new Float32Array(N * MATERIALS);
  const solid = new Uint8Array(N);
  const open = [];
  for (let c = 0; c < N; c += 1) {
    const i = c % nx, j = Math.floor(c / nx) % ny, k = Math.floor(c / (nx * ny));
    if (i === 0 || j === 0 || k === 0 || i === nx - 1 || j === ny - 1 || k === nz - 1) {
      solid[c] = 1;
      fraction[c * MATERIALS] = 1;
    } else open.push(c);
  }
  const sim = createSolver({ grid, fraction, solid, contents: { cells: [], masses: [] }, ...scene(open) }, { contentsFuel: FUEL, ignitionFuel: FUEL, seed: 1, emitAbove: 1e9, ...options });
  return { sim, open };
}

test("13.9 item 6: FDS's critical flame temperatures, and the criterion against its closed form", () => {
  assert.equal(criticalFlameTemperature(METHANE), 1507 + 273.15);
  assert.equal(criticalFlameTemperature({ name: "propane" }), 1447 + 273.15);
  assert.equal(criticalFlameTemperature(FUEL), 1427 + 273.15);
  assert.equal(criticalFlameTemperature({ criticalFlameTemperature: 1300 }), 1300 + 273.15);
  // A cell of vitiated air: the criterion turns where the closed form says, for a lean share of fuel.
  const { sim, open } = shellBox([4, 4, 4], 0.25, () => ({}), { extinction: 1 });
  const c = open[0], o = c * NS, st = stoichiometry(METHANE);
  for (const T of [293.15, 600, 1000]) {
    sim.T[c] = T;
    const set = (yO) => {
      sim.Y.fill(0, o, o + NS);
      sim.Y[o + SPECIES.O2] = yO;
      sim.Y[o + SPECIES.CO2] = (Y_AIR - yO) * 1.1;
      sim.Y[o + SPECIES.H2O] = (Y_AIR - yO) * 0.6;
      sim.rho[c] = 1;
    };
    // The closed form at its fixed point: the diluent depends on the oxygen the gas is set with.
    let lo = 1e-3, hi = Y_AIR;
    for (let it = 0; it < 60; it += 1) {
      const mid = (lo + hi) / 2;
      set(mid);
      if (mid >= criticalOxygen(st, T, TA, diluent(sim.Y, o))) hi = mid;
      else lo = mid;
    }
    const y = hi;
    set(y * 1.01);
    assert.equal(flameSustained(sim, c, 1e-6, st, TA, false), true, `T ${T}: burns 1 % above ${y}`);
    set(y * 0.99);
    assert.equal(flameSustained(sim, c, 1e-6, st, TA, false), false, `T ${T}: out 1 % below ${y}`);
  }
  sim.T[c] = st.cft + 1;
  assert.equal(flameSustained(sim, c, 1e-6, st, TA, false), true, "at the critical flame temperature, always");
});

test("13.9 item 6: a burner in a sealed box stops when the box's oxygen falls to the critical flame temperature's, within 0.5 % by volume", () => {
  const Q = 20e3;
  const { sim, open } = shellBox([10, 9, 10], 0.25, (cells) => ({ burner: { cells, hrr: [[0, Q], [1e6, Q]], radiantFraction: 0, rays: 0, fuel: METHANE } }), { extinction: 1 });
  const b = sim.burner, st = b.stoich;
  const share = (Q * DT) / st.heat / open.length;
  let last = null, stopped = null;
  while (sim.time < 2000 - 1e-9 && !stopped) {
    // The cells that can burn their share at this step's start, by the closed form.
    const burning = open.filter((c) => {
      const o = c * NS;
      const D = diluent(sim.Y, o);
      return sim.Y[o + SPECIES.O2] >= criticalOxygen(st, sim.T[c], TA, D) && sim.Y[o + SPECIES.O2] * sim.rho[c] * sim.V > share * st.o2;
    });
    const state = { T: burning.length ? burning.reduce((a, c) => a + sim.T[c] * sim.rho[c], 0) / burning.reduce((a, c) => a + sim.rho[c], 0) : NaN };
    step(sim, DT);
    const box = { m: 0, o2: 0, D: 0, yO: 0 };
    for (const c of open) {
      const m = sim.rho[c] * sim.V;
      box.m += m;
      box.o2 += m * oxygenByVolume(sim.Y, c * NS);
      box.D += m * diluent(sim.Y, c * NS);
      box.yO += m * sim.Y[c * NS + SPECIES.O2];
    }
    const reading = { time: sim.time, x: box.o2 / box.m, D: box.D / box.m, yO: box.yO / box.m, T: state.T };
    if (b.flameRate * 1 < 0.01 * Q) stopped = reading;
    else last = reading;
  }
  assert.ok(stopped, "the burner stopped");
  // The analytic value at the cells that burned last, the box's diluent and O2: by mass, then by volume.
  const yStar = criticalOxygen(st, last.T, TA, last.D);
  const xStar = (stopped.x * yStar) / stopped.yO;
  console.log(`burner in a sealed box: stopped at ${stopped.time.toFixed(1)} s, box O2 ${(100 * stopped.x).toFixed(2)} % by volume; the critical flame temperature's ${(100 * xStar).toFixed(2)} % (cells that burned last at ${last.T.toFixed(0)} K)`);
  assert.ok(Math.abs(stopped.x - xStar) <= 0.005, `${stopped.x} against ${xStar}`);
});

/**
 * Plan 13.10's second check, written after the first failed (and so to be
 * weighed): (a) the same burner in a sealed box whose walls exchange no heat,
 * its mean oxygen at the stop within 0.5 % by volume of the analytic value
 * for the mixture it holds; (b) at the stop, every cell that held fuel and
 * burned within 0.1 % oxygen by volume of its own threshold, from its own
 * temperature and composition. The burner's cells that burned in the last
 * step that burned are those whose oxygen that step's burner stage took.
 */
test("13.10 item 6, second check: a uniform sealed box stops at the analytic oxygen, and every burning cell at its own threshold", async () => {
  const { burnerStep } = await import("./flamescapes.js");
  const Q = 20e3;
  const { sim, open } = shellBox([10, 9, 10], 0.25, (cells) => ({ burner: { cells, hrr: [[0, Q], [1e6, Q]], radiantFraction: 0, rays: 0, fuel: METHANE } }), { extinction: 1, wallConvection: 0 });
  const b = sim.burner, st = b.stoich;
  /** A cell's threshold by volume (0 where it is at or above the critical flame temperature: it never goes out). */
  const threshold = (c) => {
    const o = c * NS;
    if (sim.T[c] >= st.cft) return 0;
    const y = criticalOxygen(st, sim.T[c], TA, diluent(sim.Y, o));
    if (!(y > 0)) return 0;
    return (oxygenByVolume(sim.Y, o) * y) / sim.Y[o + SPECIES.O2];
  };
  let stopped = null, lastBurning = [];
  while (sim.time < 3000 - 1e-9 && !stopped) {
    // Which cells this step's burner stage burns in: run it on a copy of the gas.
    const copy = { ...sim, Y: sim.Y.slice(), rho: sim.rho.slice(), T: sim.T.slice(), stats: { ...sim.stats }, zones: sim.zones && { ...sim.zones, source: sim.zones.source.slice() }, burner: { ...b } };
    burnerStep(copy, DT);
    const burning = open.filter((c) => copy.Y[c * NS + SPECIES.O2] < sim.Y[c * NS + SPECIES.O2]);
    step(sim, DT);
    if (b.flameRate < 0.01 * Q) stopped = { time: sim.time };
    else lastBurning = burning;
  }
  assert.ok(stopped, "the burner stopped");
  let m = 0, x = 0, Tm = 0, Tmax = 0;
  for (const c of open) {
    const w = sim.rho[c] * sim.V;
    m += w;
    x += w * oxygenByVolume(sim.Y, c * NS);
    Tm += w * sim.T[c];
    Tmax = Math.max(Tmax, sim.T[c]);
  }
  x /= m;
  Tm /= m;
  // (a) The box is uniform: the analytic value for its mixture, its cells' mass-weighted mean threshold.
  let xStar = 0;
  for (const c of open) xStar += (sim.rho[c] * sim.V * threshold(c)) / m;
  // (b) Every cell that burned in the last burning step, against its own threshold.
  const worst = lastBurning.reduce((a, c) => Math.max(a, Math.abs(oxygenByVolume(sim.Y, c * NS) - threshold(c))), 0);
  console.log(`second check: stopped at ${stopped.time.toFixed(1)} s, box at ${Tm.toFixed(0)} K (hottest ${Tmax.toFixed(0)} K; critical flame temperature ${st.cft.toFixed(0)} K); (a) box O2 ${(100 * x).toFixed(3)} % by volume against ${(100 * xStar).toFixed(3)} %; (b) ${lastBurning.length} cells burned last, worst ${(100 * worst).toFixed(3)} % from their thresholds`);
  assert.ok(Math.abs(x - xStar) <= 0.005, `(a) ${x} against ${xStar}`);
  assert.ok(worst <= 0.001, `(b) ${worst}`);
});

test("13.9 item 6: off, and in fresh air, burners burn as before", () => {
  const run = (extinction) => {
    const { sim } = shellBox([10, 9, 10], 0.25, (cells) => ({ burner: { cells: cells.slice(0, 4), hrr: [[0, 20e3], [1e6, 20e3]], radiantFraction: 0, rays: 0, fuel: METHANE } }), { extinction });
    for (let s = 0; s < 50; s += 1) step(sim, DT);
    return sim.stats.released;
  };
  const off = run(0), on = run(1);
  assert.ok(Math.abs(on / off - 1) < 1e-9, `fresh air: released ${on} with extinction, ${off} without`);
});

/**
 * Plan 13.13's attempt 3 for item 6 (rule 1 of 13.12: the first check took
 * its reference for a mixture the box did not hold; written after two
 * failures, and so to be weighed). The first check's own case: the 20 kW
 * methane burner in the sealed box whose walls cool it (their default
 * convection), no leakage. The reference is each cell's own threshold, from
 * its temperature and composition at the stop (the second check's, 0 at or
 * above the critical flame temperature). Passes if (a) the box's
 * gas-mass-weighted mean oxygen at the stop is within 0.5 % by volume of the
 * gas-mass-weighted mean of its cells' thresholds; (b) every cell that burned
 * in the last step that burned is within 0.1 % by volume of its own
 * threshold; (c) the run differs from the same run with extinction off (the
 * stop's time or the heat released by then), so that the model is exercised.
 */
test("13.13 item 6, attempt 3: the cooled sealed box stops with its oxygen at its cells' own thresholds, and differs from the run without extinction", async () => {
  const { burnerStep } = await import("./flamescapes.js");
  const Q = 20e3;
  const run = (extinction) => {
    const { sim, open } = shellBox([10, 9, 10], 0.25, (cells) => ({ burner: { cells, hrr: [[0, Q], [1e6, Q]], radiantFraction: 0, rays: 0, fuel: METHANE } }), { extinction });
    const b = sim.burner, st = b.stoich;
    const threshold = (c) => {
      const o = c * NS;
      if (sim.T[c] >= st.cft) return 0;
      const y = criticalOxygen(st, sim.T[c], TA, diluent(sim.Y, o));
      if (!(y > 0)) return 0;
      return (oxygenByVolume(sim.Y, o) * y) / sim.Y[o + SPECIES.O2];
    };
    let stopped = null, lastBurning = [];
    while (sim.time < 3000 - 1e-9 && !stopped) {
      // Which cells this step's burner stage burns in: run it on a copy of the gas.
      const copy = { ...sim, Y: sim.Y.slice(), rho: sim.rho.slice(), T: sim.T.slice(), stats: { ...sim.stats }, zones: sim.zones && { ...sim.zones, source: sim.zones.source.slice() }, burner: { ...b } };
      burnerStep(copy, DT);
      const burning = open.filter((c) => copy.Y[c * NS + SPECIES.O2] < sim.Y[c * NS + SPECIES.O2]);
      step(sim, DT);
      if (b.flameRate < 0.01 * Q) stopped = { time: sim.time, released: sim.stats.released };
      else lastBurning = burning;
    }
    let m = 0, x = 0, xStar = 0, Tm = 0, Tlo = Infinity, Thi = 0, xlo = Infinity, xhi = 0;
    for (const c of open) {
      const w = sim.rho[c] * sim.V, xc = oxygenByVolume(sim.Y, c * NS);
      m += w;
      x += w * xc;
      xStar += w * threshold(c);
      Tm += w * sim.T[c];
      Tlo = Math.min(Tlo, sim.T[c]);
      Thi = Math.max(Thi, sim.T[c]);
      xlo = Math.min(xlo, xc);
      xhi = Math.max(xhi, xc);
    }
    const worst = lastBurning.reduce((a, c) => Math.max(a, Math.abs(oxygenByVolume(sim.Y, c * NS) - threshold(c))), 0);
    return { stopped, x: x / m, xStar: xStar / m, T: Tm / m, Tlo, Thi, xlo, xhi, burned: lastBurning.length, worst };
  };
  const on = run(1), off = run(0);
  assert.ok(on.stopped && off.stopped, "both runs stopped");
  console.log(`attempt 3: with extinction stopped at ${on.stopped.time.toFixed(1)} s, ${(on.stopped.released / 1e6).toFixed(4)} MJ; box ${on.T.toFixed(0)} K (${on.Tlo.toFixed(0)} to ${on.Thi.toFixed(0)} K), O2 ${(100 * on.xlo).toFixed(2)} to ${(100 * on.xhi).toFixed(2)} % by volume`);
  console.log(`  (a) box O2 ${(100 * on.x).toFixed(3)} % by volume against its cells' mean threshold ${(100 * on.xStar).toFixed(3)} % (${(100 * (on.x - on.xStar)).toFixed(3)} %)`);
  console.log(`  (b) ${on.burned} cells burned in the last burning step, worst ${(100 * on.worst).toFixed(3)} % by volume from their thresholds`);
  console.log(`  (c) without extinction stopped at ${off.stopped.time.toFixed(1)} s, ${(off.stopped.released / 1e6).toFixed(4)} MJ; box O2 ${(100 * off.x).toFixed(3)} % by volume`);
  assert.ok(Math.abs(on.x - on.xStar) <= 0.005, `(a) ${on.x} against ${on.xStar}`);
  assert.ok(on.burned > 0 && on.worst <= 0.001, `(b) ${on.burned} cells, worst ${on.worst}`);
  assert.ok(on.stopped.time !== off.stopped.time || on.stopped.released !== off.stopped.released, "(c) the run is the same as without extinction");
});
