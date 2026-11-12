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

test("13.9 item 6: off, and in fresh air, burners burn as before", () => {
  const run = (extinction) => {
    const { sim } = shellBox([10, 9, 10], 0.25, (cells) => ({ burner: { cells: cells.slice(0, 4), hrr: [[0, 20e3], [1e6, 20e3]], radiantFraction: 0, rays: 0, fuel: METHANE } }), { extinction });
    for (let s = 0; s < 50; s += 1) step(sim, DT);
    return sim.stats.released;
  };
  const off = run(0), on = run(1);
  assert.ok(Math.abs(on / off - 1) < 1e-9, `fresh air: released ${on} with extinction, ${off} without`);
});
