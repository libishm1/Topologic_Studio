/**
 * Likely ignition points: where in this model a fire most plausibly starts,
 * from the elements and rooms the IFC names, ranked by the ignition-source
 * review (wiki/research/ignition-sources-2026-11-05.md; catalogue in
 * ignitionCatalog.js).
 *
 * Matching, per element and scenario (the review's match confidences):
 *   1.0  the scenario's entity with its predefined type (IfcElectricAppliance
 *        ELECTRICCOOKER, IfcFurniture SOFA)
 *   0.9  the scenario's entity, named as the scenario's item
 *   0.7  any candidate element named as the item (exporters write cookers and
 *        fridges as IfcBuildingElementProxy or IfcFlowTerminal: the review's
 *        corpus check found no typed appliance in 45 models)
 *   0.4  no element, but a room named as the scenario's room (a kitchen)
 * times the entity entry's own weight. A name on the scenario's exclusion
 * list (a range hood is not a range) never matches.
 *
 * Ranking: score = w x confidence / N, w the scenario's share of fire deaths
 * (residential, US 2019-2023; non-residential uses that table's share, or
 * half the residential one, flagged), N the candidates matched to the same
 * scenario, so one sofa in a flat outranks one of forty desks.
 */

import { IGNITION_SCENARIOS } from "./ignitionCatalog.js";
import { IGNITION_CONTEXTS } from "./ignitionContexts.js";
import { footprintIndex, roomsFromSpaces } from "./rooms.js";

export { IGNITION_CONTEXTS };

export const CONFIDENCE = { typed: 1, entityAndName: 0.9, name: 0.7, room: 0.4 };
/** Weight for a scenario with no death share in the review (flagged in the result). */
export const UNKNOWN_WEIGHT = 0.005;

const compiled = new Map();
function pattern(source) {
  if (!source) return null;
  if (!compiled.has(source)) compiled.set(source, new RegExp(source, "i"));
  return compiled.get(source);
}

/** The ranking weight of a scenario for an occupancy, and whether it was estimated. */
export function scenarioWeight(s, occupancy = "residential") {
  if (occupancy === "non-residential") {
    if (s.nonResidentialShare != null) return { weight: s.nonResidentialShare, estimated: false };
    if (s.deathShare != null) return { weight: 0.5 * s.deathShare, estimated: true };
    return { weight: UNKNOWN_WEIGHT, estimated: true };
  }
  // A known share, zero included (review 12); only a missing one is estimated.
  if (s.deathShare != null) return { weight: s.deathShare, estimated: false };
  return { weight: UNKNOWN_WEIGHT, estimated: true };
}

/** Confidence that one element is one scenario's ignition source (0 when not). */
export function matchElement(s, record) {
  const name = record.name || "";
  const type = (record.type || "").toUpperCase();
  const predefined = (record.predefined || "").toUpperCase();
  const exclude = pattern(s.nameExclude);
  if (exclude && name && exclude.test(name)) return 0;
  const named = Boolean(name && pattern(s.nameRegex)?.test(name));
  let best = 0;
  for (const e of s.entities) {
    if (e.entity !== type) continue;
    if (e.predefinedType && predefined === e.predefinedType) best = Math.max(best, CONFIDENCE.typed * e.weight);
    else if (named) best = Math.max(best, CONFIDENCE.entityAndName * e.weight);
  }
  if (!best && named) best = CONFIDENCE.name;
  return best;
}

/** The catalogue's scenarios for a context, with its class and labels applied. */
export function scenariosFor(context = "any", scenarios = IGNITION_SCENARIOS) {
  const c = IGNITION_CONTEXTS.find((x) => x.id === context);
  if (!c?.scenarios) return scenarios;
  return scenarios
    .filter((s) => c.scenarios.includes(s.id))
    .map((s) => ({ ...s, ...(c.fireClass ? { fireClass: c.fireClass } : {}), ...(c.labels?.[s.id] ? { label: c.labels[s.id] } : {}) }));
}

/**
 * Rank candidate ignition points.
 *
 * @param {Array} records  elements: {itemId, type (IFC class), name, predefined, position: [x, y, z]}
 * @param {Array} rooms    IfcSpace rooms: {itemId, name, position}
 * @param {object} opts    occupancy: "residential" | "non-residential"; context (IGNITION_CONTEXTS id);
 *                         limit; scenarios (for tests)
 * @returns {Array} [{scenario, itemId, name, position, confidence, weight, estimated, score, byRoom}]
 */
export function rankIgnitionPoints(
  records,
  rooms = [],
  { occupancy = "residential", context = "any", limit = 8, scenarios = IGNITION_SCENARIOS, skip = context === "deliberate" ? [] : ["intentional-accelerant"] } = {},
) {
  const found = [];
  for (const s of scenariosFor(context, scenarios)) {
    if (skip.includes(s.id)) continue;
    const matched = [];
    for (const record of records) {
      const confidence = matchElement(s, record);
      if (confidence > 0) matched.push({ record, confidence, byRoom: false });
    }
    // No element: a room named for the scenario stands in for it.
    if (!matched.length && s.spaceRegex) {
      const space = pattern(s.spaceRegex);
      for (const room of rooms) {
        if (room.name && space.test(room.name)) matched.push({ record: room, confidence: CONFIDENCE.room, byRoom: true });
      }
    }
    if (!matched.length) continue;
    const { weight, estimated } = scenarioWeight(s, occupancy);
    for (const m of matched) {
      found.push({
        scenario: s,
        itemId: m.record.itemId,
        name: m.record.name || "",
        position: m.record.position,
        confidence: m.confidence,
        weight,
        estimated,
        byRoom: m.byRoom,
        score: (weight * m.confidence) / matched.length,
      });
    }
  }
  found.sort((a, b) => b.score - a.score || b.confidence - a.confidence);
  // One entry per element: its best scenario.
  const seen = new Set();
  const out = [];
  for (const c of found) {
    const key = `${c.byRoom ? "room" : "item"}:${c.itemId}`;
    if (seen.has(key)) continue;
    seen.add(key);
    out.push(c);
    if (out.length >= limit) break;
  }
  return out;
}

/** An element's fire starts within this far of it in plan, and this far under it (m). */
const ELEMENT_REACH = 3;

/**
 * The walkable place a candidate's fire starts from: a node of the graph, or
 * -1 when it has none. A room's is the floor place in that room nearest its
 * middle in plan. An element's is the nearest floor place at or under it, in
 * the element's own room when it stands in one. Stairs, doors and lifts are no
 * place for either.
 *
 * @param {object} graph  {nodes, kinds, agentHeight, upAxis}
 * @param {object} c      a candidate of rankIgnitionPoints: {position: [x, y, z], byRoom, itemId}
 * @param {object} rooms  {list: roomsFromSpaces(...), index: footprintIndex(list)} (rooms.js)
 */
export function ignitionPlace(graph, c, rooms) {
  const { nodes: P, kinds, agentHeight = 0.75, upAxis = "y" } = graph;
  const up = "xyz".indexOf(upAxis), [h0, h1] = [0, 1, 2].filter((d) => d !== up);
  const x0 = c.position[h0], z0 = c.position[h1], y0 = c.position[up];
  let room = -1;
  if (c.byRoom) {
    room = rooms.list.findIndex((r) => r.itemId === c.itemId);
    if (room < 0) return -1;
  } else {
    // The room under an element: the highest floor at or under it that is a room's there.
    for (let d = -0.3; d <= ELEMENT_REACH && room < 0; d += 0.3) room = rooms.index.roomAt(x0, z0, y0 - d, 0.31);
  }
  let best = -1, bestD = Infinity;
  for (let v = 0; v < P.length / 3; v += 1) {
    if (kinds?.[v]) continue;
    const x = P[v * 3 + h0], z = P[v * 3 + h1], floor = P[v * 3 + up] - agentHeight;
    const plan = Math.hypot(x - x0, z - z0), drop = y0 - floor;
    if (!c.byRoom && (drop < -0.3 || drop > ELEMENT_REACH || plan > ELEMENT_REACH)) continue;
    const d = plan + (c.byRoom ? 0 : Math.max(0, drop));
    if (d >= bestD || (room >= 0 && rooms.index.roomAt(x, z, floor) !== room)) continue;
    [best, bestD] = [v, d];
  }
  return best;
}

/**
 * The ranked candidates that have a place to start from, each with it
 * (`place`, a node) and at it (`position`), so what is offered is where the
 * fire goes: the nearest node to a room's middle was often on a stair or in the
 * room beside it. `left` counts those passed over to fill the list.
 *
 * @returns {{candidates: Array, left: number}}
 */
export function placeCandidates(graph, ranked, spaces, { limit = 8 } = {}) {
  const list = roomsFromSpaces(spaces, graph.upAxis || "y");
  const rooms = { list, index: footprintIndex(list) };
  const candidates = [];
  let left = 0;
  for (const c of ranked) {
    if (candidates.length >= limit) break;
    if (!c.position) continue;  // no geometry in the file
    const place = ignitionPlace(graph, c, rooms);
    if (place < 0) left += 1;
    else candidates.push({ ...c, place, position: [0, 1, 2].map((d) => graph.nodes[place * 3 + d]) });
  }
  return { candidates, left };
}

/** The IFC classes worth reading for candidates (the union of the catalogue's entities). */
export const CANDIDATE_CLASSES = [...new Set(IGNITION_SCENARIOS.flatMap((s) => s.entities.map((e) => e.entity)))];

// Re-exported for the tests and callers that had it from here.
export { centroidOf } from "./centroid.js";
