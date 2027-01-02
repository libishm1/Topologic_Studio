/**
 * Where the smoke a fire run made has gone, and what to say when much of it
 * went nowhere.
 *
 * The solver's default transport does not conserve mass: after each step's
 * heat sources it sets every cell's density again from its temperature
 * (flamescapes.js updateDensity). Gas that burning contents, a battery or a
 * metal add is not pushed out of its cell, so that reset deletes it, with the
 * soot, the carbon monoxide and the fuel vapour it carries. A design fire over
 * unburnt contents loses about 1 %, burning contents and batteries 60 to 90 %.
 * The error is on the unsafe side: the air reads cleaner than the fire's own
 * smoke would leave it. Counting it changes no result.
 */
/** The share of its smoke a run may lose before it says so; visibility goes as one over the soot, so it reads about as much better. */
export const SMOKE_LOST_LIMIT = 0.1;
/** Soot (kg) too little to count: spread to a 10 m visibility it fills a third of a cubic metre, so losing it hides nothing. */
const LEAST_SOOT = 1e-5;

/**
 * A run's soot (kg): made by burning and pyrolysis, in the gas at its end,
 * settled on surfaces, gone out of the grid or up its smoke fans, and `lost`,
 * the share of what was made that is in none of them (0 to 1). Null when the
 * run made next to none, or was stopped with values that are no numbers.
 */
export function smokeBudget({ made, gas, walls, left }) {
  if (!(made > LEAST_SOOT)) return null;
  const lost = 1 - (gas + walls + left) / made;
  return Number.isFinite(lost) ? { made, gas, walls, left, lost: Math.max(0, lost) } : null;
}

const percent = (share) => `${Math.round(100 * share)} %`;

/** The run card's line, or null when the run kept its smoke. */
export function smokeLine(smoke) {
  if (!(smoke?.lost >= SMOKE_LOST_LIMIT)) return null;
  return `Smoke counted: ${percent(1 - smoke.lost)} of what the fire made. The rest was lost in the calculation, so visibility reads better than it should, and toxic gas lower.`;
}

/** Why a check on such a run cannot be a pass (performanceCheck.js `doubt`), or null. */
export function smokeDoubt(smoke) {
  if (!(smoke?.lost > SMOKE_LOST_LIMIT)) return null;
  return `the fire run lost ${percent(smoke.lost)} of the smoke it made, so its air reads cleaner than it should and this cannot be a pass`;
}
