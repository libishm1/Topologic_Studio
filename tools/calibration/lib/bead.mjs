/**
 * The temperature a thermocouple bead would show in the model's gas
 * (wiki/research/fire-calibration-plan-2026-11-11.md, section 16.61, item 3):
 * a second reading beside the gas temperature, made after a run from what it
 * stored. Nothing here is part of the solver.
 *
 * The bead (the rule of 16.61, fixed before this file was written): a steady
 * balance of convection from the gas and radiation to the surroundings,
 *
 *   h (T_g - T_b) = eps sigma (T_b^4 - T_s^4),
 *
 * a sphere of diameter 1 mm and emissivity 0.85 (the defaults of FDS's
 * thermocouple, FDS User's Guide and Technical Reference Guide, device
 * chapter), h from the Ranz-Marshall relation for a sphere,
 *
 *   Nu = 2 + 0.6 Re^(1/2) Pr^(1/3),   Re = rho U D / mu,   h = Nu k / D,
 *
 * with the model's own speed U at the cell and the gas's properties at T_g.
 * The bead's lag (a few seconds for 1 mm) is left out. T_s is the temperature
 * of black surroundings that would give the bead the same incident radiation;
 * FDS's bead takes the integrated intensity U/4 in the place of sigma T_s^4.
 *
 * The gas's properties are dry air's at one atmosphere (the bead sits in
 * smoke that is mostly air): Sutherland's viscosity with the constants the
 * solver uses for its soot deposition, a fit of air's specific heat, and the
 * conductivity from them at a Prandtl number of 0.7 (within 5 % of the
 * tabulated conductivity from 300 to 1000 K).
 */

export const SIGMA = 5.670374419e-8; // W / (m^2 K^4)
/** The bead of the rule: FDS's default thermocouple (diameter, emissivity). */
export const BEAD = Object.freeze({ diameter: 0.001, emissivity: 0.85 });
export const PRANDTL = 0.7;

/** Air's dynamic viscosity, Pa s: Sutherland's law (1.716e-5 Pa s at 273.15 K, S = 110.4 K). */
export const viscosity = (T) => 1.716e-5 * (T / 273.15) ** 1.5 * ((273.15 + 110.4) / (T + 110.4));

/**
 * Dry air's specific heat, J/(kg K): a fit of the tabulated values (1005 at
 * 300 K, 1051 at 600 K, 1099 at 800 K, 1141 at 1000 K, 1175 at 1200 K), within
 * 1 % from 250 to 1300 K.
 */
export const specificHeat = (T) => (T <= 800 ? 1002.5 + 2.75e-4 * (Math.max(T, 200) - 200) ** 2 : 1101.5 + 0.2 * (Math.min(T, 1500) - 800));

/** Dry air at one atmosphere and T kelvin: density (ideal gas), viscosity, conductivity (mu cp / Pr). */
export function air(T) {
  const mu = viscosity(T);
  return { rho: (101325 * 0.028964) / (8.314462618 * T), mu, k: (mu * specificHeat(T)) / PRANDTL };
}

/** Ranz and Marshall's Nusselt number of a sphere. */
export const nusselt = (Re, Pr = PRANDTL) => 2 + 0.6 * Math.sqrt(Math.max(0, Re)) * Math.cbrt(Pr);

/** The bead's convective coefficient, W/(m^2 K), in gas at Tg (K) moving at `speed` (m/s). */
export function beadCoefficient(Tg, speed, diameter = BEAD.diameter) {
  const g = air(Tg);
  const Re = (g.rho * Math.abs(speed) * diameter) / g.mu;
  return (nusselt(Re) * g.k) / diameter;
}

/**
 * The root T_b of h (Tg - T_b) = eps sigma (T_b^4 - Ts^4), kelvin. The left
 * side less the right falls as T_b rises, so the one root lies between Ts
 * and Tg: Newton's step from the middle, replaced by a bisection whenever it
 * would leave the bracket. Exact ends: no radiation, or surroundings at the
 * gas's temperature, gives Tg itself (the same number, not a nearby one); no
 * convection gives Ts.
 */
export function solveBead(Tg, Ts, h, eps = BEAD.emissivity) {
  if (!Number.isFinite(Tg) || !Number.isFinite(Ts) || !(Tg > 0) || !(Ts >= 0)) return NaN;
  const es = eps * SIGMA;
  if (!(es > 0) || Ts === Tg) return Tg;
  if (!(h > 0)) return Ts;
  let lo = Math.min(Tg, Ts), hi = Math.max(Tg, Ts);
  const f = (x) => h * (Tg - x) - es * (x ** 4 - Ts ** 4);
  let x = 0.5 * (lo + hi);
  for (let it = 0; it < 200; it += 1) {
    const fx = f(x);
    if (fx === 0) return x;
    if (fx > 0) lo = x;
    else hi = x;
    const step = fx / (h + 4 * es * x ** 3);
    let next = x + step;
    if (!(next > lo && next < hi)) next = 0.5 * (lo + hi);
    if (Math.abs(next - x) <= 1e-12 * x || hi - lo <= 1e-12 * x) return next;
    x = next;
  }
  return x;
}

/**
 * The bead's reading, kelvin, in gas at Tg moving at `speed` with surroundings
 * at Ts. Ts equal to Tg returns Tg itself (the present reading).
 */
export function beadTemperature(Tg, speed, Ts, bead = BEAD) {
  if (Ts === Tg) return Tg;
  return solveBead(Tg, Ts, beadCoefficient(Tg, speed, bead.diameter), bead.emissivity);
}

/**
 * The temperature of black surroundings that radiate to the bead as several
 * surfaces do, each over `weights` of the bead's view (equal if not given):
 * the fourth-power mean.
 */
export function surroundings(temperatures, weights = null) {
  let sum = 0, total = 0;
  temperatures.forEach((T, q) => {
    const w = weights ? weights[q] : 1;
    sum += w * T ** 4;
    total += w;
  });
  return total > 0 ? (sum / total) ** 0.25 : NaN;
}
