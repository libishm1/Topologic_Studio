/**
 * The flame put out where it cannot burn (calibration plan 13.9, item 6):
 * plan 13.18's attempt 4, FDS's extinction model 1, the default of its
 * default mode (VLES), with FDS's values (FDS master 10c758f, fire.f90
 * EXTINCT_1, read.f90 Y_O2_MIN, data.f90). Attempts 1 to 3 took FDS's model
 * 2: the first check failed (f83977c, flamescapes/extinction-prototype), the
 * second could not fail (b92dfc4), and attempt 3 passed its check but failed
 * two unit tests (0048490; GPU port d1f8b6c, flamescapes/extinction-wip).
 * The boxes are sealed, as 13.13 sets: no leakage.
 */
import test from "node:test";
import assert from "node:assert/strict";
import { DEFAULTS, KELVIN, METHANE, MOLAR, NS, SPECIES, createSolver, criticalFlameTemperature, flameSustained, lowerOxygenLimit, step, stoichiometry } from "./flamescapes.js";
import { MATERIALS } from "./voxelize.js";

const TA = DEFAULTS.ambient;
const DT = DEFAULTS.dt;
const FUEL = { heatOfCombustion: 17.5e6, yields: { co2: 1.27, co: 0.004, soot: 0.015 }, embers: false, ignitionTemperature: 300 };
const Y_AIR = 0.232;
// FDS's values as data.f90 gives them (lower oxygen limit by volume, critical flame temperature C), and FDS's free-burn temperature, K.
const FDS = { methane: { x: 0.139, t: 1507 }, heptane: { x: 0.134, t: 1497 }, unlisted: { x: 0.135, t: 1427 } };
const T_FB = 600 + 273.15;

/** FDS's Y_OI: oxygen's mass fraction in oxygen and nitrogen at x by volume, with this solver's molar masses. */
const yOI = (x) => (x * 0.032) / (x * 0.032 + (1 - x) * 0.028);

/** FDS's model 1 limit (fire.f90 EXTINCT_1) at T, in double precision: 0 at or above the free-burn temperature. */
function limit({ x, t }, T) {
  if (!(T < T_FB)) return 0;
  const cft = t + 273.15;
  return (yOI(x) * (cft - T)) / (cft - TA);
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
  const sim = createSolver({ grid, fraction, solid, contents: { cells: [], masses: [] }, ...scene(open) }, { contentsFuel: FUEL, ignitionFuel: FUEL, seed: 1, emitAbove: 1e9, leakage: [], ...options });
  return { sim, open };
}

test("13.18 item 6: FDS's critical flame temperatures and lower oxygen limits, by name, own, or FDS's default", () => {
  assert.equal(criticalFlameTemperature(METHANE), 1507 + KELVIN);
  assert.equal(criticalFlameTemperature({ name: "propane" }), 1447 + KELVIN);
  assert.equal(criticalFlameTemperature(FUEL), 1427 + KELVIN);
  assert.equal(criticalFlameTemperature({ criticalFlameTemperature: 1300 }), 1300 + KELVIN);
  assert.equal(lowerOxygenLimit(METHANE), 0.139);
  assert.equal(lowerOxygenLimit({ name: "n-heptane" }), 0.134);
  assert.equal(lowerOxygenLimit(FUEL), 0.135);
  assert.equal(lowerOxygenLimit({ lowerOxygenLimit: 0.12 }), 0.12);
  assert.equal(DEFAULTS.freeBurnTemperature, 600);
});

/**
 * Plan 13.18 (d): the criterion against FDS's closed form. One open cell of
 * the sealed box, its fields set directly; three fuels (methane, a fuel named
 * N-HEPTANE, an unnamed fuel); air vitiated with CO2 and H2O (attempt 3's
 * unit check's), alone and with fuel vapour at 1.5 and 3 times what its
 * oxygen can burn; at T_ambient, 400, 600 and 800 K, T_fb -+ 1 K, 1200 K
 * and T_OI + 1 K. The closed form in double precision at the cell's stored
 * temperature. Wherever Y_lim > 0 the flame lives at Y_lim (1 + 1e-4) and
 * goes out at Y_lim (1 - 1e-4); above T_fb it lives at Y_O2 = 1e-5.
 */
test("13.18 item 6 (d): the criterion turns where FDS's model 1 says, for three fuels, with and without vapour, cold and hot", () => {
  const { sim, open } = shellBox([4, 4, 4], 0.25, () => ({}), { extinction: 1 });
  const c = open[0], o = c * NS;
  const fuels = [["methane", METHANE, FDS.methane], ["N-HEPTANE", { ...FUEL, name: "N-HEPTANE" }, FDS.heptane], ["unnamed", FUEL, FDS.unlisted]];
  let turned = 0, hot = 0;
  for (const [label, fuel, fds] of fuels) {
    const st = stoichiometry(fuel);
    for (const rich of [0, 1.5, 3]) {
      const set = (yO) => {
        sim.Y.fill(0, o, o + NS);
        sim.Y[o + SPECIES.O2] = yO;
        sim.Y[o + SPECIES.CO2] = (Y_AIR - yO) * 1.1;
        sim.Y[o + SPECIES.H2O] = (Y_AIR - yO) * 0.6;
        sim.Y[o + SPECIES.FUEL] = (rich * yO) / st.o2;
        sim.rho[c] = 1;
      };
      for (const T0 of [TA, 400, 600, 800, T_FB - 1, T_FB + 1, 1200, fds.t + 273.15 + 1]) {
        sim.T[c] = T0;
        const T = sim.T[c];
        const y = limit(fds, T);
        const where = `${label}, vapour ${rich} times its oxygen's, ${T.toFixed(2)} K, Y_lim ${y}`;
        if (y > 0) {
          set(y * (1 + 1e-4));
          assert.equal(flameSustained(sim, c, st), true, `${where}: lives 1e-4 above`);
          set(y * (1 - 1e-4));
          assert.equal(flameSustained(sim, c, st), false, `${where}: out 1e-4 below`);
          turned += 1;
        } else {
          assert.ok(T > T_FB, where);
          set(1e-5);
          assert.equal(flameSustained(sim, c, st), true, `${where}: above the free-burn temperature, lives`);
          hot += 1;
        }
      }
    }
  }
  assert.equal(turned, 3 * 3 * 5);
  assert.equal(hot, 3 * 3 * 3);
});

/**
 * Plan 13.18 (e): the oxygen index at 20 C. One cell of oxygen and nitrogen
 * only, at T_ambient = 293.15 K; for each fuel the flame lives at X_O2 =
 * X_OI (1 + 1e-4) by volume and goes out at X_OI (1 - 1e-4), the volume
 * fraction carried to mass with this solver's molar masses.
 */
test("13.18 item 6 (e): at 20 C in oxygen and nitrogen the flame goes out at FDS's lower oxygen limit by volume", () => {
  assert.equal(TA, 293.15);
  const { sim, open } = shellBox([4, 4, 4], 0.25, () => ({}), { extinction: 1 });
  const c = open[0], o = c * NS;
  sim.T[c] = TA;
  for (const [label, fuel, fds] of [["methane", METHANE, FDS.methane], ["N-HEPTANE", { ...FUEL, name: "N-HEPTANE" }, FDS.heptane], ["unnamed", FUEL, FDS.unlisted]]) {
    const st = stoichiometry(fuel);
    const set = (x) => {
      sim.Y.fill(0, o, o + NS);
      sim.Y[o + SPECIES.O2] = (x * MOLAR[SPECIES.O2]) / (x * MOLAR[SPECIES.O2] + (1 - x) * 0.028);
      sim.rho[c] = 1;
    };
    set(fds.x * (1 + 1e-4));
    assert.ok(Math.abs(oxygenByVolume(sim.Y, o) / (fds.x * (1 + 1e-4)) - 1) < 1e-6);
    assert.equal(flameSustained(sim, c, st), true, `${label}: lives 1e-4 above ${fds.x} by volume`);
    set(fds.x * (1 - 1e-4));
    assert.equal(flameSustained(sim, c, st), false, `${label}: out 1e-4 below ${fds.x} by volume`);
  }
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
 * Plan 13.18's attempt 4 for item 6, its acceptance copied from 13.13's
 * attempt 3. The first check's own case: the 20 kW methane burner over every
 * open cell of the sealed box whose walls cool it (their default
 * convection), no leakage. The reference is each cell's own threshold at the
 * stop: model 1's Y_lim at its temperature (0 at or above 600 C), carried
 * to volume as the cell's oxygen by volume times Y_lim / Y_O2. Passes if (a)
 * the box's gas-mass-weighted mean oxygen at the stop is within 0.5 % by
 * volume of the gas-mass-weighted mean of its cells' thresholds; (b) every
 * cell that burned in the last step that burned is within 0.1 % by volume of
 * its own threshold; (c) the run differs from the same run with extinction
 * off (the stop's time or the heat released by then), so that the model is
 * exercised.
 */
test("13.18 item 6, attempt 4: the cooled sealed box stops with its oxygen at its cells' own thresholds, and differs from the run without extinction", async () => {
  const { burnerStep } = await import("./flamescapes.js");
  const Q = 20e3;
  const run = (extinction) => {
    const { sim, open } = shellBox([10, 9, 10], 0.25, (cells) => ({ burner: { cells, hrr: [[0, Q], [1e6, Q]], radiantFraction: 0, rays: 0, fuel: METHANE } }), { extinction });
    const b = sim.burner;
    const threshold = (c) => {
      const o = c * NS;
      const y = limit(FDS.methane, sim.T[c]);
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
  console.log(`attempt 4: with extinction stopped at ${on.stopped.time.toFixed(1)} s, ${(on.stopped.released / 1e6).toFixed(4)} MJ; box ${on.T.toFixed(0)} K (${on.Tlo.toFixed(0)} to ${on.Thi.toFixed(0)} K), O2 ${(100 * on.xlo).toFixed(2)} to ${(100 * on.xhi).toFixed(2)} % by volume`);
  console.log(`  (a) box O2 ${(100 * on.x).toFixed(3)} % by volume against its cells' mean threshold ${(100 * on.xStar).toFixed(3)} % (${(100 * (on.x - on.xStar)).toFixed(3)} %)`);
  console.log(`  (b) ${on.burned} cells burned in the last burning step, worst ${(100 * on.worst).toFixed(3)} % by volume from their thresholds`);
  console.log(`  (c) without extinction stopped at ${off.stopped.time.toFixed(1)} s, ${(off.stopped.released / 1e6).toFixed(4)} MJ; box O2 ${(100 * off.x).toFixed(3)} % by volume`);
  assert.ok(Math.abs(on.x - on.xStar) <= 0.005, `(a) ${on.x} against ${on.xStar}`);
  assert.ok(on.burned > 0 && on.worst <= 0.001, `(b) ${on.burned} cells, worst ${on.worst}`);
  assert.ok(on.stopped.time !== off.stopped.time || on.stopped.released !== off.stopped.released, "(c) the run is the same as without extinction");
});
