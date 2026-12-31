/**
 * What a building's height asks of it: sprinklers. The values and the clauses
 * are shared by the code check (codeCheck.js) and the sprinkler layout's
 * requirement report (sprinklers.js).
 */

/** A storey this high with this many people needs sprinklers throughout, in any occupancy group. */
export const TALL = Object.freeze({
  sbc: 17,
  ibc: 16.764,
  occupants: 30,
  clause:
    "SBC 801-CR-2018 903.2.11.3: a storey with 30 or more occupants 17 m or more above the lowest Civil Defense vehicle access; IBC 2021 903.2.11.3: 55 ft (16.764 m) or more above the lowest fire department vehicle access (open parking structures and Group F-2 excepted)",
});
export const HIGH_RISE_RULE = "IBC 2021 403.3: sprinklers throughout a high-rise building (SBC 201 not read)";

const up = (h) => `${h.toFixed(1)} m`;

/**
 * Whether the height calls for sprinklers and the building has them.
 *
 * A floor counts as one people use when it holds TALL.occupants, or, for the
 * high-rise rule, when it is at least half the size of the largest storey: a
 * stair head or a small plant room on the roof is not known to be occupied, so
 * it makes the answer "cannot tell".
 *
 * @param {object} o
 *   storeys      [{above, area, occupants, occupantsGross}] above: m over the level of exit discharge
 *   missing      [{above}] levels with floor in the model and none on the graph
 *   limit        the high-rise height, m
 *   sprinklered
 * @returns {{status: string, text: string, clause: string, why?: string}}  "n/a" where the height asks for none;
 *          `why`: the reasons alone, where they are required
 */
export function sprinklerCheck({ storeys = [], missing = [], limit, sprinklered = false }) {
  const tall = Math.min(TALL.sbc, TALL.ibc);
  const clause = `${TALL.clause}; ${HIGH_RISE_RULE}`;
  const top = (list) => list.reduce((a, b) => (b.above > a.above ? b : a));
  const high = storeys.filter((s) => s.above >= tall - 1e-9 && s.occupants > 0);
  const largest = Math.max(0, ...storeys.map((s) => s.area));
  const full = high.filter((s) => s.occupants >= TALL.occupants);
  const rise = high.filter((s) => s.above > limit && s.area >= largest / 2);
  const reasons = [];
  if (full.length) {
    const s = top(full);
    reasons.push(`the floor ${up(s.above)} above the level of exit discharge holds at least ${s.occupants} occupants (${TALL.occupants} from ${up(tall)})`);
  }
  if (rise.length) reasons.push(`${full.length ? "" : `with an occupied floor ${up(top(rise).above)} above the level of exit discharge, `}the building is a high-rise`);
  if (reasons.length) {
    const why = reasons.join(", and ");
    return {
      status: sprinklered ? "pass" : "fail",
      text: `${sprinklered ? "sprinklers are required and switched on" : "sprinklers are required, and the check runs without them"}: ${why}`,
      clause,
      why,
    };
  }
  const open = [];
  const close = high.filter((s) => (s.occupantsGross ?? s.occupants) >= TALL.occupants);
  const small = high.filter((s) => s.above > limit);
  const off = missing.filter((s) => s.above >= tall - 1e-9);
  if (close.length) open.push(`the floor ${up(top(close).above)} up holds at least ${top(close).occupants} occupants, about ${top(close).occupantsGross} with the floor under partitions, and ${TALL.occupants} would require them`);
  if (small.length) open.push(`the floor ${up(top(small).above)} up is small (${Math.round(top(small).area)} m²): if people work there, and it is not a stair head or a plant room, the building is a high-rise`);
  if (off.length) open.push(`the floor ${up(top(off).above)} up is not on the graph, so its people are not counted`);
  if (open.length) {
    return sprinklered
      ? { status: "pass", text: "sprinklers may be required at this height, and are switched on", clause }
      : { status: "cannot tell", text: `sprinklers may be required: ${open.join("; ")}`, clause };
  }
  return { status: "n/a", text: `the height asks for no sprinklers: no floor ${up(tall)} up or higher holds ${TALL.occupants} occupants`, clause };
}
