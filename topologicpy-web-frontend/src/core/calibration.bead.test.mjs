/**
 * Item 3 of plan 16.61, temperatures read as a thermocouple bead:
 * tools/calibration/lib/bead.mjs against closed forms. Post-processing only,
 * so "off" is the present reading: surroundings at the gas's own temperature
 * give the gas's temperature itself, to the last bit. "On" is the bead's
 * correction: a bead in hot gas with cooler surroundings reads low, and
 * faster gas brings it nearer the gas. The suite's --store-bead, which only
 * stores what the reading needs, leaves every pair as it was; that is checked
 * on full runs, not here. Run with npm test, or alone:
 *   node --test src/core/calibration.bead.test.mjs
 */
import test from "node:test";
import assert from "node:assert/strict";
import { BEAD, SIGMA, air, beadCoefficient, beadTemperature, nusselt, solveBead, specificHeat, surroundings, viscosity } from "../../../tools/calibration/lib/bead.mjs";

const K = 273.15;
const close = (a, b, tol, what) => assert.ok(Math.abs(a - b) <= tol, `${what}: ${a} against ${b} (tolerance ${tol})`);

/**
 * The balance as a quartic x^4 + a x - b = 0 (a = h / (eps sigma), b = a Tg +
 * Ts^4), solved in closed form by Ferrari's method: with y the real root of
 * y^3 + 4 b y - a^2 = 0 (Cardano), x = (-sqrt(y) + sqrt(2 a / sqrt(y) - y)) / 2.
 */
function ferrari(Tg, Ts, h, eps) {
  const a = h / (eps * SIGMA), b = a * Tg + Ts ** 4;
  const d = Math.sqrt(a ** 4 / 4 + ((4 * b) / 3) ** 3);
  const y = Math.cbrt(a * a / 2 + d) + Math.cbrt(a * a / 2 - d);
  return (-Math.sqrt(y) + Math.sqrt((2 * a) / Math.sqrt(y) - y)) / 2;
}

test("FDS's verification case: a bead between walls at 20 and 500 C with no convection reads 380.3 C", () => {
  // FDS Verification Guide: T = ((T1^4 + T2^4) / 2)^(1/4) - 273.15 = 380.3 C.
  const Ts = surroundings([20 + K, 500 + K]);
  close(Ts - K, 380.3, 0.05, "the surroundings");
  // No convection: the bead takes the surroundings' temperature, whatever the gas's.
  for (const Tg of [20 + K, 300 + K, 900 + K]) close(solveBead(Tg, Ts, 0, BEAD.emissivity) - K, 380.3, 0.05, `gas at ${Tg} K`);
  // A vanishing coefficient tends to the same reading.
  close(solveBead(20 + K, Ts, 1e-9) - K, 380.3, 0.05, "h tending to 0");
});

test("surroundings at the gas's temperature give the gas's temperature itself", () => {
  for (const Tg of [293.15, 350.123456789, 612.3399658203125, 1200]) {
    for (const U of [0, 0.01, 0.5, 3, 20]) assert.equal(beadTemperature(Tg, U, Tg), Tg);
    assert.equal(solveBead(Tg, Tg, 50), Tg);
  }
});

test("no radiation (emissivity 0) gives the gas's temperature; no convection gives the surroundings'", () => {
  assert.equal(solveBead(700, 300, 80, 0), 700);
  assert.equal(solveBead(700, 300, 0, 0.85), 300);
});

test("a constructed balance is recovered: Tg made from a chosen bead temperature", () => {
  for (const Tb of [320, 450, 600, 900, 1300]) {
    for (const Ts of [293.15, 400, 800]) {
      for (const h of [5, 60, 150, 800]) {
        for (const eps of [0.3, 0.85, 1]) {
          const Tg = Tb + (eps * SIGMA * (Tb ** 4 - Ts ** 4)) / h;
          if (!(Tg > 0)) continue;
          close(solveBead(Tg, Ts, h, eps), Tb, 1e-7 * Tb, `Tb ${Tb}, Ts ${Ts}, h ${h}, eps ${eps}`);
        }
      }
    }
  }
});

test("the root equals Ferrari's closed form of the quartic", () => {
  for (const Tg of [330, 500, 800, 1200]) {
    for (const Ts of [293.15, 450, 1000]) {
      for (const h of [20, 100, 400]) close(solveBead(Tg, Ts, h, 0.85), ferrari(Tg, Ts, h, 0.85), 1e-6 * Tg, `Tg ${Tg}, Ts ${Ts}, h ${h}`);
    }
  }
});

test("the root lies between the surroundings and the gas, and leaves no residual", () => {
  for (const [Tg, Ts] of [[900, 293.15], [293.15, 900], [305, 300], [2000, 1]]) {
    for (const h of [1e-6, 1, 100, 1e6]) {
      const Tb = solveBead(Tg, Ts, h);
      assert.ok(Tb >= Math.min(Tg, Ts) && Tb <= Math.max(Tg, Ts), `in the bracket: ${Tb}`);
      const scale = h * Math.abs(Tg - Ts) + 0.85 * SIGMA * Math.abs(Tg ** 4 - Ts ** 4);
      close(h * (Tg - Tb) - 0.85 * SIGMA * (Tb ** 4 - Ts ** 4), 0, 1e-9 * scale, `residual at Tg ${Tg}, Ts ${Ts}, h ${h}`);
    }
  }
  assert.ok(Number.isNaN(solveBead(NaN, 300, 10)));
});

test("a bead hotter than its surroundings reads low, colder reads high; faster gas brings it nearer the gas", () => {
  const cold = [0, 0.1, 1, 10].map((U) => beadTemperature(800, U, 293.15));
  cold.forEach((Tb) => assert.ok(Tb < 800 && Tb > 293.15));
  for (let q = 1; q < cold.length; q += 1) assert.ok(cold[q] > cold[q - 1]);
  assert.ok(beadTemperature(320, 0.5, 900) > 320);
});

test("Ranz and Marshall: still gas gives Nu = 2 and h = 2 k / D; the relation's own value at Re 100", () => {
  assert.equal(nusselt(0), 2);
  close(nusselt(100, 1), 8, 1e-12, "Nu at Re 100, Pr 1");
  close(nusselt(100), 2 + 6 * Math.cbrt(0.7), 1e-12, "Nu at Re 100, Pr 0.7");
  for (const T of [300, 600, 1000]) close(beadCoefficient(T, 0), (2 * air(T).k) / 0.001, 1e-9, `still gas at ${T} K`);
  // By hand at 600 K and 1 m/s: Re = rho U D / mu.
  const g = air(600);
  close(beadCoefficient(600, 1), ((2 + 0.6 * Math.sqrt((g.rho * 0.001) / g.mu) * Math.cbrt(0.7)) * g.k) / 0.001, 1e-9, "600 K, 1 m/s");
});

test("air's properties against tabulated values (density and viscosity within 3 %, conductivity within 5 %)", () => {
  // Dry air at one atmosphere: density kg/m^3, viscosity Pa s, conductivity W/(m K), specific heat J/(kg K).
  const table = [
    [300, 1.1614, 1.846e-5, 0.0263, 1007],
    [600, 0.5804, 3.058e-5, 0.0469, 1051],
    [1000, 0.3482, 4.244e-5, 0.0667, 1141],
  ];
  for (const [T, rho, mu, k, cp] of table) {
    const g = air(T);
    close(g.rho / rho, 1, 0.03, `density at ${T} K`);
    close(viscosity(T) / mu, 1, 0.03, `viscosity at ${T} K`);
    close(g.k / k, 1, 0.05, `conductivity at ${T} K`);
    close(specificHeat(T) / cp, 1, 0.01, `specific heat at ${T} K`);
  }
});

test("the linear limit: a small difference gives Tb = (h Tg + hr Ts) / (h + hr), hr = 4 eps sigma T^3", () => {
  const Tg = 500, Ts = 499, h = 100;
  const hr = 4 * 0.85 * SIGMA * 499.5 ** 3;
  close(solveBead(Tg, Ts, h), (h * Tg + hr * Ts) / (h + hr), 1e-3, "linearised");
});
