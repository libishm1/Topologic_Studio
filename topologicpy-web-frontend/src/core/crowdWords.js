/**
 * What the page says of how a walk ended (core/crowd.js simulateCrowd), in one
 * place for the Results card and the People leaving panel: with people still
 * inside there is no time by which everyone is out, and those still queueing
 * when the walk stopped are not cut off by a fire. Nor is everyone out where
 * some floor reaches no exit (`trapped`): nobody walks from there. On its own
 * so the page need not load the crowd to say it.
 */

/** How long after they may leave a walk is followed, s: past it, the page says more than this. */
export const WALK_LIMIT = 3600;

const n = (x) => x.toLocaleString("en");
const s = (x) => `${n(Math.round(x))} s`;

/** Out, still inside, and of these cut off by the fire or still on the way when the walk stopped. */
export function walkEnd(result) {
  const inside = result?.inside || 0;
  const cutOff = Math.min(inside, result?.cutOff || 0);
  return { out: Math.max(0, (result?.people || 0) - inside), inside, cutOff, walking: inside - cutOff };
}

/** The Results card's exit time. */
export function exitTimeText(result) {
  const { out, inside, walking } = walkEnd(result);
  // With people left out of the simulation the queues are shorter than they would be.
  const capped = result.capped && result.wanted > 0;
  const crowd = `(crowd${capped ? `, ${n(result.people)} of ${n(result.wanted)} people` : ""})`, last = `${capped ? "over " : ""}${s(result.lastOut)}`;
  if (!inside && !result.trapped) return `${last} ${crowd}`;
  if (walking > 0) return `More than ${s(result.stoppedAt ?? result.lastOut)} ${crowd}: ${n(walking)} still on the way`;
  return out ? `${last} for the ${n(out)} who get out ${crowd}` : `Nobody gets out ${crowd}`;
}

/** When the playback has shown everything: the last one out, or the last step of those still inside. */
export const walkShown = (result) => Math.max(result?.lastOut || 0, (result?.inside > 0 && result?.lastMove) || 0);

/** What stands beside the clock once the playback has passed the end. */
export function clockNote(result, time, { leaveAtExit = true } = {}) {
  if (!(time > walkShown(result))) return "";
  const { inside, cutOff, walking } = walkEnd(result);
  if (inside) return walking ? ` (${n(inside)} still inside when the walk stopped)` : ` (${n(cutOff)} still inside, cut off by the fire)`;
  if (result.trapped > 0) return " (everyone who can reach an exit is out)";
  return leaveAtExit ? " (everyone is out)" : " (the last is out; they walk on to where they gather)";
}

/** The panel's sentence on how it ended. */
export function lastOutText(result) {
  const { out, inside, cutOff, walking } = walkEnd(result);
  if (!inside) return `the last is out at ${s(result.lastOut)}`;
  const left = [cutOff ? `${n(cutOff)} cut off by the fire` : "", walking ? `${n(walking)} still on the way when the walk stopped at ${s(result.stoppedAt ?? result.lastOut)}` : ""].filter(Boolean).join(" and ");
  return out ? `the last of the ${n(out)} who get out leaves at ${s(result.lastOut)}; ${left}` : `nobody gets out: ${left}`;
}
