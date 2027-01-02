/**
 * What a result was made with, and whether the page is still set to that. One
 * rule for every result kept on screen (the fire run, the performance check,
 * the extinguisher attempt, the egress map and the accessibility audit): the
 * result carries a plain object of its inputs, named in words the reader
 * knows, and the card compares it with the same object made now. Where an
 * answer takes milliseconds (the code check) it is worked out again instead.
 */

const list = (x) => Array.isArray(x) || ArrayBuffer.isView(x);
const same = (a, b) => Object.is(a, b) || (list(a) && list(b) && a.length === b.length && a.every((x, i) => same(x, b[i])));

/** The names of the inputs that are no longer what a result was made with; none when nothing was kept with it. */
export function changedSince(made, now) {
  if (!made || !now) return [];
  return [...new Set([...Object.keys(made), ...Object.keys(now)])].filter((key) => !same(made[key], now[key]));
}

/** What a card says of a result made with other inputs, or "" when it is current. `again`: what to do. */
export function changedText(changed, again, lead = "Made with other settings.") {
  if (!changed.length) return "";
  const names = changed.length > 3 ? `${changed.slice(0, 3).join(", ")} and more` : changed.length > 1 ? `${changed.slice(0, -1).join(", ")} and ${changed.at(-1)}` : changed[0];
  return `${lead} Changed since: ${names}. ${again}`;
}

/**
 * Why the performance check is not made on this plan, or "": its deadlines are
 * to its own exits and round its own walls, and a walk worked out now to
 * others would mix the two, and could pass a place on an exit not in the case.
 */
export function otherCase(planned, now) {
  const other = [["forecastExits", "leads to other exits"], ["useWalls", "goes round other walls"]].filter(([key]) => planned && planned[key] !== now[key]);
  if (!other.length) return "";
  return `The plan ${other.length > 1 ? "leads to other exits, round other walls," : other[0][1]} than are set now. Plan again, then check.`;
}

/** What the egress map's card says when it, or else the fine measure kept beside a map made again since, is of other settings than `now`. */
export function mapStale({ result, made, fine }, now) {
  if (!result) return "";
  // The audit's profile changes no walk.
  const kept = { ...(fine?.made ?? now), profile: undefined };
  return changedText(changedSince(made, now), "Map again.") || changedText(changedSince(kept, now), "Measure finely again.", "The fine measure was made with other settings.");
}

/** The settings a two-zone fire, and a fire on the graph, is worked out from; a PlumeGraph run's are RUN_SETTINGS (state/useStudio.js). */
export const ZONE_FIRE_SETTINGS = Object.freeze(["fireModel", "fireMaxSteps", "zoneGrowth", "zonePeakKw", "zoneHorizon", "zoneSmoke", "zoneUntenableC"]);
export const GRAPH_FIRE_SETTINGS = Object.freeze(["fireModel", "fireMaxSteps", "forecastSecondsPerStep", "untenableAbove", "useWalls"]);

const FIRE_WORDS = {
  fireModel: "the fire model",
  fireMaxSteps: "steps",
  zoneGrowth: "the fire's growth",
  zonePeakKw: "the fire's peak",
  zoneHorizon: "the run's length",
  flamescapesClass: "what burns first",
  flamescapesGrowth: "the fire's growth",
  flamescapesFireLoad: "the fire load",
  flamescapesDoors: "doors",
  flamescapesDoorShare: "doors",
  flamescapesDoorSeed: "doors",
  flamescapesWindows: "windows",
  flamescapesVentilation: "ventilation",
  flamescapesTerminalFlow: "ventilation",
  flamescapesSource: "where the results come from",
  flamescapesFdsBox: "where the results come from",
  sprinklers: "sprinklers",
  sprinklerSource: "sprinklers",
  sprinklerHazard: "sprinklers",
  sprinklerResponse: "sprinklers",
  sprinklerMode: "sprinklers",
  sprinklerOpenOn: "sprinklers",
};

/** The inputs of the fire on screen, or of the one a start now would make: `keys` its settings, `point` its place, `length` a PlumeGraph run's. */
export function fireInputs(settings, { keys, point, length = null }) {
  const made = { "the fire's place": point };
  if (length !== null) made["the run's length"] = length;
  for (const key of keys) (made[FIRE_WORDS[key] ?? "other fire settings"] ||= []).push(settings[key]);
  return made;
}
