/**
 * Scoring rules for the paired task scorers (audit 2026-12-18, D.3). The
 * task scorers (t111, t117, t118b, t119b) are rescored with these as new
 * versions; the frozen ones stay as they ran.
 *
 * - Censored values: a time that was never reached within the run (null,
 *   undefined, NaN or +Infinity) is right-censored, beyond the horizon. It is
 *   never dropped and never read as minus infinity: sheltering in place that
 *   never becomes untenable is the best outcome, not the worst.
 * - Medians count the censored values as larger than every observed one; when
 *   half or more are censored the median is itself censored (+Infinity).
 * - Signs carry a tie band: differences within it count as ties (0).
 * - A gate whose input is missing fails.
 */

/** True when a value is censored (not observed before the horizon). */
export const isCensored = (x) => x == null || Number.isNaN(x) || x === Infinity;

/** Median with right-censored values ranked above every observed one; +Infinity when the middle is censored. */
export function medianCensored(values) {
  const list = Array.from(values);
  if (!list.length) return null;
  const seen = list.filter((x) => !isCensored(x)).sort((a, b) => a - b);
  const ranked = seen.concat(new Array(list.length - seen.length).fill(Infinity));
  const m = ranked.length >> 1;
  return ranked.length % 2 ? ranked[m] : (ranked[m - 1] + ranked[m]) / 2;
}

/** Sign of b - a with censoring (+Infinity beyond the horizon) and a tie band: 1, -1 or 0. */
export function signCensored(a, b, band = 0) {
  const ca = isCensored(a), cb = isCensored(b);
  if (ca && cb) return 0;
  if (ca) return -1;
  if (cb) return 1;
  const d = b - a;
  return Math.abs(d) <= band ? 0 : Math.sign(d);
}

/** b - a, +Infinity or -Infinity when one side is censored, null when both are. */
export function deltaCensored(a, b) {
  const ca = isCensored(a), cb = isCensored(b);
  if (ca && cb) return null;
  if (ca) return -Infinity;
  if (cb) return Infinity;
  return b - a;
}

/** A sign test over paired differences: positives, negatives and ties (within the band). */
export function signCounts(pairs, band = 0) {
  const out = { pos: 0, neg: 0, ties: 0 };
  for (const [a, b] of pairs) {
    const s = signCensored(a, b, band);
    if (s > 0) out.pos += 1;
    else if (s < 0) out.neg += 1;
    else out.ties += 1;
  }
  return out;
}

/** A gate value <= limit; a missing or non-finite value fails. */
export const gateAtMost = (value, limit) => typeof value === "number" && Number.isFinite(value) && value <= limit;

/** A claim made only where two readouts (e.g. DEVC and PLOT3D) give the same class; else "Unsettled". */
export const agreeOrUnsettled = (a, b) => (a != null && a === b ? a : "Unsettled");
