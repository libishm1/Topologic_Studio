/**
 * Follows the checks of the route during a fire: the first step with no safe
 * route, and the step by which there was one again. Smoke that has cleared
 * opens the same way again, and without this such a route read as never touched.
 *
 * @returns {(found: boolean, step: number) => {lostAt: number|null, safeBy: number|null}}
 *          for each check in turn; safeBy is null while there is none
 */
export function followRoute() {
  let lostAt = null, safeBy = null;
  return (found, step) => {
    if (!found) {
      lostAt ??= step;
      safeBy = null;
    } else if (lostAt !== null) safeBy ??= step;
    return { lostAt, safeBy };
  };
}

/** What the card about the route during the fire is headed, and whether all is well. */
export function routeHeading({ found, lostAt, safeBy, firstChange, clearBy }, step) {
  if (found === false) return { ok: false, text: "No safe route" };
  if (Number.isFinite(lostAt)) return { ok: false, text: `No safe route from step ${lostAt}; one again by step ${safeBy}` };
  if (!Number.isFinite(firstChange)) return { ok: true, text: `Route still clear at step ${step}` };
  return { ok: true, text: `Changed at step ${firstChange}${Number.isFinite(clearBy) ? `; clear again by step ${clearBy}` : ""}` };
}
