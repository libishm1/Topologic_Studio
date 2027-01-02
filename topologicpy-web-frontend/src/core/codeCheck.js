/**
 * A first code check of the egress on the walkable graph, for an office
 * (occupancy group B): walking distance to an exit, exits per storey against
 * the occupant load, exit separation, exit door widths, and whether the
 * building is high-rise.
 *
 * Each limit is the stricter of two codes, so a pass meets both (the user's
 * rule, 2026-11-07: it has to pass SBC 2018, with IBC 2021 where it is
 * stricter):
 * - the Saudi Fire Code SBC 801-CR-2018, Chapter 10 (means of egress), read
 *   in a licensed copy and cited by clause and value only;
 * - the International Building Code 2021, which the current SBC 2024 edition
 *   appears to follow (its table of contents keeps IBC 2021's sections).
 * SBC 801-CR-2024 replaces the 2018 values when its text is available. The
 * high-rise provisions are SBC 201's, which was not read, so they are IBC
 * 2021's (wiki/research/fire-suppression-sprinklers-2026-11-07.md). Each check
 * reports pass, fail or cannot tell, with the clauses of both codes.
 *
 * What the graph measures, and what it assumes:
 * - An exit is entered at an exit door on the storey that has them (the
 *   level of exit discharge) and at the door into a stair elsewhere: the
 *   code measures "to the entrance to an exit", which on an upper storey is
 *   the exit stair's enclosure. Whether a stair is enclosed is not read; every
 *   stair counts as an exit stair.
 * - Distances are walked on the storey's own graph, never through walls.
 * - The occupant load uses the storey's walkable area, which is less than the
 *   gross area the code divides, so it is a lower bound. Where a pass rests on
 *   it and the load is just under a limit, the gross area is estimated too
 *   (grossFloor.js), and the answer is "cannot tell" if that is over the limit.
 */

import { APART_M, buildingGraph, separateBuildings } from "./buildings.js";
import { DOOR_CLAUSES, doorReading, swingBeside, undecidedText } from "./doorWidths.js";
import { RAMP_EGRESS, rampRuns, separateWays } from "./exitWays.js";
import { grossFactor } from "./grossFloor.js";
import { pairOfLeaves } from "./ifcSemantics.js";
import { doubtfulText } from "./exitEvidence.js";
import { lostLevels } from "./lostFloor.js";
import { settleOutdoors } from "./openFloor.js";
import { csr, edgeLengths } from "./route.js";
import { TALL, sprinklerCheck } from "./tallBuilding.js";
import { withoutWallLinks } from "./wallLinks.js";

const KIND_FLOOR = 0;
const KIND_STAIR = 1;
const KIND_DOOR = 2;
const KIND_ESCALATOR = 4;
/** Exit entrances closer than this (m) are one exit: double doors, two doors into one lobby. */
const MERGE_M = 2;
/** A flight that ends more than this (m) below every floor it joins has no floor drawn at its foot. */
const LOOSE_FOOT_M = 1.5;
/** Plan bounding-box gap (m) within which stacked stair flights on a shared floor component belong to one enclosure. */
const STAIR_ENCLOSURE_GAP = 1.8;

/**
 * Area weight of a graph node in floor-area and occupant-load sums (1 for
 * regular floor lattice cells; 0 for wall-face hugWalls nodes and added
 * door, stair, lift or escalator nodes). Shared with performanceCheck.js and
 * egressMap.js so floor area and occupant load never double-count added nodes.
 */
export function nodeAreaWeight(graph, v) {
  if (graph.areaWeight) return graph.areaWeight[v];
  const k = graph.kinds ? graph.kinds[v] : KIND_FLOOR;
  if (k !== KIND_FLOOR) return 0;
  if (graph.wallFace && graph.wallFace[v]) return 0;
  if (graph.landing && graph.landing[v]) return 0;
  return 1;
}

/** Group B limits of SBC 801-CR-2018, Chapter 10, with their clauses. */
export const SBC2018_B = Object.freeze({
  occupantArea: { value: 9, clause: "SBC 801-CR-2018 Table 1004.1.2: business areas, 9 m² gross per occupant" },
  travel: { unsprinklered: 60, sprinklered: 90, clause: "SBC 801-CR-2018 Table 1017.2: Group B, 60 m, 90 m with sprinklers" },
  exitsPerStorey: { rows: [[500, 2], [1000, 3], [Infinity, 4]], clause: "SBC 801-CR-2018 Table 1006.3.1: 1 to 500 occupants 2 exits, 501 to 1,000 3, more 4" },
  singleExit: {
    first: { occupants: 49, travel: 23 },
    second: { occupants: 29, travel: 23 },
    sprinkleredTravel: 30,
    clause: "SBC 801-CR-2018 Table 1006.3.2(2): one exit for Group B only on the first storey (49 occupants) or second (29), within 23 m (30 m with sprinklers)",
  },
  separation: { unsprinklered: 1 / 2, sprinklered: 1 / 3, clause: "SBC 801-CR-2018 1007.1.1: 1/2 of the diagonal, 1/3 with sprinklers" },
  doorWidth: { value: 0.8, clause: "SBC 801-CR-2018 1010.1.1: 800 mm clear" },
  highRise: { value: 23, clause: "SBC 801-CR-2018 Chapter 2: an occupied floor more than 23 m above the lowest Civil Defense vehicle access" },
});

/** Group B limits of IBC 2021, with their clauses. */
export const IBC2021_B = Object.freeze({
  occupantArea: { value: 13.94, clause: "IBC 2021 Table 1004.5: 150 sq ft (13.94 m²) gross" },
  travel: { unsprinklered: 60.96, sprinklered: 91.44, clause: "IBC 2021 Table 1017.2: 200 ft (60.96 m), 300 ft (91.44 m) with sprinklers" },
  exitsPerStorey: { rows: [[500, 2], [1000, 3], [Infinity, 4]], clause: "IBC 2021 Table 1006.3.3" },
  singleExit: {
    first: { occupants: 49, travel: 22.86 },
    second: { occupants: 29, travel: 22.86 },
    sprinkleredTravel: 30.48,
    clause: "IBC 2021 Table 1006.3.4(2): within 75 ft (22.86 m), 100 ft (30.48 m) with sprinklers; not from the third storey up",
  },
  separation: { unsprinklered: 1 / 2, sprinklered: 1 / 3, clause: "IBC 2021 1007.1.1" },
  doorWidth: { value: 0.813, clause: "IBC 2021 1010.1.1: 32 in (813 mm) clear" },
  highRise: { value: 22.86, clause: "IBC 2021 Section 202: more than 75 ft (22.86 m) above the lowest fire department vehicle access" },
  highRiseProvisions: [
    { above: 22.86, text: "smokeproof exit enclosures (IBC 2021 403.5.4) and luminous egress path markings (403.5.5, 1025); SBC 201 not read" },
    { above: 36.58, text: "at least two fire service access elevators (IBC 2021 403.6.1, above 120 ft); SBC 201 not read" },
    { above: 128.0, text: "an additional exit stair, unless occupant evacuation elevators are provided (IBC 2021 403.5.2, above 420 ft); SBC 201 not read" },
  ],
});

/**
 * The stricter of two codes' limits, so a pass meets both: a smaller area per
 * occupant, travel distance or high-rise height, a larger door width,
 * separation or number of exits. Each clause names both codes.
 */
export function stricter(a, b, source) {
  const lo = Math.min;
  const hi = Math.max;
  const both = (x, y) => `${x.clause}; ${y.clause}`;
  const highRise = lo(a.highRise.value, b.highRise.value);
  return Object.freeze({
    source,
    occupantArea: { value: lo(a.occupantArea.value, b.occupantArea.value), clause: both(a.occupantArea, b.occupantArea) },
    travel: {
      unsprinklered: lo(a.travel.unsprinklered, b.travel.unsprinklered),
      sprinklered: lo(a.travel.sprinklered, b.travel.sprinklered),
      clause: both(a.travel, b.travel),
    },
    exitsPerStorey: {
      rows: a.exitsPerStorey.rows.map(([upTo, n], k) => [upTo, hi(n, b.exitsPerStorey.rows[k][1])]),
      clause: both(a.exitsPerStorey, b.exitsPerStorey),
    },
    singleExit: {
      first: { occupants: lo(a.singleExit.first.occupants, b.singleExit.first.occupants), travel: lo(a.singleExit.first.travel, b.singleExit.first.travel) },
      second: { occupants: lo(a.singleExit.second.occupants, b.singleExit.second.occupants), travel: lo(a.singleExit.second.travel, b.singleExit.second.travel) },
      sprinkleredTravel: lo(a.singleExit.sprinkleredTravel, b.singleExit.sprinkleredTravel),
      clause: both(a.singleExit, b.singleExit),
    },
    separation: {
      unsprinklered: hi(a.separation.unsprinklered, b.separation.unsprinklered),
      sprinklered: hi(a.separation.sprinklered, b.separation.sprinklered),
      clause: both(a.separation, b.separation),
    },
    doorWidth: { value: hi(a.doorWidth.value, b.doorWidth.value), clause: both(a.doorWidth, b.doorWidth) },
    highRise: { value: highRise, clause: both(a.highRise, b.highRise) },
    highRiseProvisions: b.highRiseProvisions.map((p, k) => (k === 0 ? { ...p, above: highRise } : p)),
  });
}

/** The limits the check applies: SBC 801-CR-2018 and IBC 2021, the stricter of each. */
export const EGRESS_B = stricter(SBC2018_B, IBC2021_B, "the stricter of SBC 801-CR-2018 and IBC 2021; SBC 801-CR-2024 replaces the 2018 values when available");

/** Indices of the axis that is up. */
const upIndex = (upAxis) => (upAxis === "z" ? 2 : upAxis === "x" ? 0 : 1);

/** The farthest two points of a set, in the horizontal plane (over its convex hull). */
function diagonal(points) {
  if (points.length < 2) return 0;
  const sorted = points.slice().sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const cross = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const lower = [], upper = [];
  for (const p of sorted) {
    while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], p) <= 0) lower.pop();
    lower.push(p);
  }
  for (let i = sorted.length - 1; i >= 0; i -= 1) {
    const p = sorted[i];
    while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], p) <= 0) upper.pop();
    upper.push(p);
  }
  const hull = lower.slice(0, -1).concat(upper.slice(0, -1));
  let best = 0;
  for (let i = 0; i < hull.length; i += 1) {
    for (let j = i + 1; j < hull.length; j += 1) best = Math.max(best, Math.hypot(hull[i][0] - hull[j][0], hull[i][1] - hull[j][1]));
  }
  return best;
}

/**
 * Check the egress on the graph.
 *
 * @param {object} graph   nodes (viewer frame, lifted by agentHeight), edges, kinds, blocked, upAxis, agentHeight, spacing
 * @param {object} opts
 *   exits        exit door nodes (ifcSemantics.exitDoors(...).nodes)
 *   levels       storey floor heights in the viewer frame (lattice.floorLevels), ascending
 *   storeyNames  names for the levels, optional
 *   exitDoors    [{widthM}] of the flagged exit doors, optional
 *   sprinklered  the building has an automatic sprinkler system
 *   useWalls     respect links blocked by walls (default true)
 *   doubtfulExits  exitDoors' `doubtful`: doors that may lead out or not, optional
 * @returns {{limits, building, storeys, doors, travel: Float64Array, limit: number}}
 */
const sortedFloors = (levels) => (levels.length ? levels.slice().sort((a, b) => a - b) : [0]);

/**
 * The storey of every node off the stairs (the highest floor at or below it,
 * within 0.5 m), and -1 on the stairs. Shared with the performance check.
 */
export function storeysOf(graph, levels = []) {
  const n = graph.nodes.length / 3;
  const up = upIndex(graph.upAxis || "y");
  const lift = graph.agentHeight || 0;
  const kinds = graph.kinds || new Uint8Array(n);
  const landing = graph.landing || null;
  const floors = sortedFloors(levels);
  const storeyOf = new Int32Array(n).fill(-1);
  for (let v = 0; v < n; v += 1) {
    if (kinds[v] === KIND_STAIR || kinds[v] === KIND_ESCALATOR || (landing && landing[v])) continue;
    const h = graph.nodes[v * 3 + up] - lift;
    let s = 0;
    for (let i = 0; i < floors.length; i += 1) if (floors[i] <= h + 0.5) s = i;
    storeyOf[v] = s;
  }
  return storeyOf;
}

/**
 * Where each storey's exits are entered: exit doors on the street-level
 * discharge storey, the doors into stairs on other storeys (alongside any
 * exterior fire-exit doors those storeys hold), each stacked stair enclosure
 * one exit. Shared with the egress map (egressMap.js), which closes exits in
 * turn.
 *
 * A ramp to another storey is a way off its storey as a stair is, if it is no
 * steeper than an egress ramp may be (exitWays.js).
 *
 * Three things a model can leave open, and how they are read here:
 * - `unsureOutdoors`: floor in no IfcSpace that nothing settles (openFloor.js)
 *   counts as indoors, or as outdoors when this is true.
 * - `looseStairs`: a flight with no floor at its foot counts as an exit stair
 *   (terrain is often not modelled), or not when this is false.
 * - `assumedStairs`: a stair the lattice assumed, where the model shows no
 *   treads that join the floors, is walked, or not when this is false.
 * codeCheck judges every reading and reports "cannot tell" where they differ.
 *
 * @returns {{storeyOf: Int32Array, floors: number[], entrances: Array<Map<number, string>>,
 *            discharge: Set<number>, dischargePocket: Uint8Array, floorComp: Int32Array,
 *            stairPiece: Int32Array, stairReachesExit: Uint8Array, waysAtOnce: Function,
 *            steepRamps: number[], indptr, neighbours, edgeIds, blocked}}
 *          entrances: per storey, node -> exit id ("door v", "stair k" or "ramp r");
 *          waysAtOnce: exitWays.js separateWays; steepRamps: per storey, the
 *          slope of a ramp off it that is too steep to count, or 0
 */
export function exitEntrances(graph, { exits = [], levels = [], useWalls = true, streetElevation = null, unsureOutdoors = false, looseStairs = true, assumedStairs = true } = {}) {
  const n = graph.nodes.length / 3;
  const up = upIndex(graph.upAxis || "y");
  const h0 = up === 0 ? 1 : 0;
  const h1 = up === 2 ? 1 : 2;
  const lift = graph.agentHeight || 0;
  const kinds = graph.kinds || new Uint8Array(n);
  const landing = graph.landing || null;
  const assumed = graph.assumed || null;
  const walls = useWalls ? graph.blocked : null;
  const blocked = assumed && !assumedStairs
    ? Uint8Array.from({ length: graph.edges.length / 2 }, (_, e) => (walls?.[e] || assumed[graph.edges[e * 2]] || assumed[graph.edges[e * 2 + 1]] ? 1 : 0))
    : walls;
  const { indptr, neighbours, edgeIds } = csr(graph);
  const floors = sortedFloors(levels);
  const storeyOf = storeysOf(graph, levels);
  const exitSet = new Set(exits);
  const settled = settleOutdoors(graph, { storeyOf, indptr, neighbours, edgeIds, blocked, exitSet, discharge: dischargeOf(exitSet, storeyOf, floors, streetElevation) });
  const exterior = settled.outdoor;
  if (unsureOutdoors) for (let v = 0; v < n; v += 1) if (settled.unsure[v]) exterior[v] = 1;

  // Walkable connected components per storey (respecting walls), kept as-is
  // for merging stacked stair flights across storeys.
  const floorParent = Int32Array.from({ length: n }, (_, i) => i);
  const findFloor = (x) => {
    while (floorParent[x] !== x) x = floorParent[x] = floorParent[floorParent[x]];
    return x;
  };
  for (let u = 0; u < n; u += 1) {
    const su = storeyOf[u];
    if (su < 0) continue;
    for (let k = indptr[u]; k < indptr[u + 1]; k += 1) {
      const w = neighbours[k];
      if (w <= u || storeyOf[w] !== su || (blocked && blocked[edgeIds[k]])) continue;
      floorParent[findFloor(u)] = findFloor(w);
    }
  }
  const floorComp = new Int32Array(n).fill(-1);
  for (let v = 0; v < n; v += 1) {
    if (storeyOf[v] >= 0) floorComp[v] = findFloor(v);
  }

  // A floor pocket is an unflagged stair landing ONLY
  // if it joins flights of the SAME stair, at least one going up and at least
  // one going down, with no room/exit/other door opening onto it. Size alone
  // never decides it, two stairs are never merged through a foyer (EX-3 A),
  // and sunken rooms with no down-flight never disappear (EX-3 B, RD-2).
  const rawFlight = new Int32Array(n).fill(-1);
  let rawFlightCount = 0;
  for (let v = 0; v < n; v += 1) {
    if (kinds[v] !== KIND_STAIR || rawFlight[v] >= 0) continue;
    const stack = [v];
    rawFlight[v] = rawFlightCount;
    while (stack.length) {
      const u = stack.pop();
      for (let k = indptr[u]; k < indptr[u + 1]; k += 1) {
        if (blocked && blocked[edgeIds[k]]) continue;
        const w = neighbours[k];
        if ((kinds[w] === KIND_STAIR || (landing && landing[w])) && rawFlight[w] < 0) {
          rawFlight[w] = rawFlightCount;
          stack.push(w);
        }
      }
    }
    rawFlightCount += 1;
  }
  const rawBox = Array.from({ length: rawFlightCount }, () => ({
    x0: Infinity,
    x1: -Infinity,
    z0: Infinity,
    z1: -Infinity,
    y0: Infinity,
    y1: -Infinity,
  }));
  for (let v = 0; v < n; v += 1) {
    const f = rawFlight[v];
    if (f < 0) continue;
    const b = rawBox[f];
    const x = graph.nodes[v * 3 + h0], z = graph.nodes[v * 3 + h1], y = graph.nodes[v * 3 + up] - lift;
    if (x < b.x0) b.x0 = x;
    if (x > b.x1) b.x1 = x;
    if (z < b.z0) b.z0 = z;
    if (z > b.z1) b.z1 = z;
    if (y < b.y0) b.y0 = y;
    if (y > b.y1) b.y1 = y;
  }

  const unflaggedLanding = new Uint8Array(n);
  if (floors.length > 0 && rawFlightCount >= 2) {
    const byComp = new Map();
    for (let v = 0; v < n; v += 1) {
      const s = storeyOf[v];
      if (s < 0) continue;
      const c = floorComp[v];
      let rec = byComp.get(c);
      if (!rec) {
        rec = {
          s,
          nodes: [],
          minH: Infinity,
          maxH: -Infinity,
          x0: Infinity,
          x1: -Infinity,
          z0: Infinity,
          z1: -Infinity,
          hasExit: false,
          hasDoor: false,
          hasExterior: false,
          flights: new Set(),
        };
        byComp.set(c, rec);
      }
      rec.nodes.push(v);
      const x = graph.nodes[v * 3 + h0], z = graph.nodes[v * 3 + h1], h = graph.nodes[v * 3 + up] - lift;
      if (h < rec.minH) rec.minH = h;
      if (h > rec.maxH) rec.maxH = h;
      if (x < rec.x0) rec.x0 = x;
      if (x > rec.x1) rec.x1 = x;
      if (z < rec.z0) rec.z0 = z;
      if (z > rec.z1) rec.z1 = z;
      if (exitSet.has(v)) rec.hasExit = true;
      if (kinds[v] === KIND_DOOR) rec.hasDoor = true;
      if (exterior?.[v]) rec.hasExterior = true;
      for (let k = indptr[v]; k < indptr[v + 1]; k += 1) {
        if (blocked && blocked[edgeIds[k]]) continue;
        const w = neighbours[k];
        if (kinds[w] === KIND_DOOR) rec.hasDoor = true;
        if (rawFlight[w] >= 0) rec.flights.add(rawFlight[w]);
      }
    }
    for (const rec of byComp.values()) {
      if (rec.hasExit || rec.hasDoor || rec.hasExterior) continue;
      if (rec.flights.size < 2) continue;
      // Must be an intermediate/recessed landing below storey s, not the storey slab itself.
      if (!(floors[rec.s] - rec.maxH > 0.05)) continue;
      const fList = [...rec.flights];
      let hasUp = false;
      let hasDown = false;
      for (const f of fList) {
        if (rawBox[f].y1 > rec.maxH + 0.15) hasUp = true;
        if (rawBox[f].y0 < rec.minH - 0.15) hasDown = true;
      }
      if (!hasUp || !hasDown) continue;
      // All flights touching this landing must belong to the same stair shaft
      // (within STAIR_ENCLOSURE_GAP horizontally); never bridge two stairs across a foyer.
      let sameStair = true;
      for (let i = 0; i < fList.length && sameStair; i += 1) {
        const a = rawBox[fList[i]];
        for (let j = i + 1; j < fList.length; j += 1) {
          const b = rawBox[fList[j]];
          const dx = Math.max(0, a.x0 - b.x1, b.x0 - a.x1);
          const dz = Math.max(0, a.z0 - b.z1, b.z0 - a.z1);
          if (Math.hypot(dx, dz) > STAIR_ENCLOSURE_GAP) {
            sameStair = false;
            break;
          }
        }
      }
      if (!sameStair) continue;
      // Landing footprint itself must stay compact within the stairwell (not a corridor/foyer).
      if (Math.hypot(rec.x1 - rec.x0, rec.z1 - rec.z0) > STAIR_ENCLOSURE_GAP * 2) continue;
      for (const v of rec.nodes) {
        unflaggedLanding[v] = 1;
        storeyOf[v] = -1;
      }
    }
  }

  // Stairs as exits: first find connected KIND_STAIR flight pieces (bridging
  // across intermediate stair landings attached to them), then group
  // vertically stacked flights of the same stair enclosure across storeys so
  // arriving and departing flights on an intermediate storey count as one exit.
  const stairPiece = new Int32Array(n).fill(-1);
  let pieces = 0;
  for (let v = 0; v < n; v += 1) {
    if (kinds[v] !== KIND_STAIR || stairPiece[v] >= 0) continue;
    const stack = [v];
    stairPiece[v] = pieces;
    while (stack.length) {
      const u = stack.pop();
      for (let k = indptr[u]; k < indptr[u + 1]; k += 1) {
        if (blocked && blocked[edgeIds[k]]) continue;
        const w = neighbours[k];
        if ((kinds[w] === KIND_STAIR || (landing && landing[w]) || unflaggedLanding[w]) && stairPiece[w] < 0) {
          stairPiece[w] = pieces;
          stack.push(w);
        }
      }
    }
    pieces += 1;
  }

  let mergedPieces = pieces;
  if (pieces > 1) {
    const boxes = Array.from({ length: pieces }, () => ({
      x0: Infinity,
      x1: -Infinity,
      z0: Infinity,
      z1: -Infinity,
      y0: Infinity,
      y1: -Infinity,
      assumed: false,
      comps: new Set(),
      storeys: new Set(),
    }));
    const P = graph.nodes;
    // Floor larger than a landing: a lobby, a raised ground floor, a room.
    const compBox = new Map();
    for (let v = 0; v < n; v += 1) {
      if (storeyOf[v] < 0) continue;
      const x = P[v * 3 + h0], z = P[v * 3 + h1];
      const c = compBox.get(floorComp[v]);
      if (!c) compBox.set(floorComp[v], [x, x, z, z]);
      else {
        if (x < c[0]) c[0] = x;
        if (x > c[1]) c[1] = x;
        if (z < c[2]) c[2] = z;
        if (z > c[3]) c[3] = z;
      }
    }
    const isRoomy = (c) => {
      const b = compBox.get(c);
      return Math.hypot(b[1] - b[0], b[3] - b[2]) > STAIR_ENCLOSURE_GAP * 2;
    };
    for (let v = 0; v < n; v += 1) {
      const p = stairPiece[v];
      if (p < 0) continue;
      const b = boxes[p];
      const x = P[v * 3 + h0], z = P[v * 3 + h1], y = P[v * 3 + up] - lift;
      if (x < b.x0) b.x0 = x;
      if (x > b.x1) b.x1 = x;
      if (z < b.z0) b.z0 = z;
      if (z > b.z1) b.z1 = z;
      if (y < b.y0) b.y0 = y;
      if (y > b.y1) b.y1 = y;
      if (assumed?.[v]) b.assumed = true;
      for (let k = indptr[v]; k < indptr[v + 1]; k += 1) {
        const w = neighbours[k];
        if (storeyOf[w] >= 0 && !(blocked && blocked[edgeIds[k]])) {
          b.comps.add(floorComp[w]);
          b.storeys.add(storeyOf[w]);
        }
      }
    }
    // Steps between two real floors of one storey (entry steps up to a raised
    // ground floor) are never part of the exit stair beside them.
    const isSteps = boxes.map((b) => b.storeys.size === 1 && b.comps.size > 1 && [...b.comps].every(isRoomy));
    const pieceParent = Int32Array.from({ length: pieces }, (_, i) => i);
    const findPiece = (x) => {
      while (pieceParent[x] !== x) x = pieceParent[x] = pieceParent[pieceParent[x]];
      return x;
    };
    for (let p = 0; p < pieces; p += 1) {
      const a = boxes[p];
      if (!a.comps.size || isSteps[p]) continue;
      for (let q = p + 1; q < pieces; q += 1) {
        const b = boxes[q];
        if (!b.comps.size || isSteps[q]) continue;
        let shared = false;
        for (const c of a.comps) if (b.comps.has(c)) { shared = true; break; }
        if (!shared) continue;
        // Vertically stacked flights (rather than parallel flights over the same rise).
        const vOverlap = Math.min(a.y1, b.y1) - Math.max(a.y0, b.y0);
        const minSpan = Math.min(a.y1 - a.y0, b.y1 - b.y0);
        // An assumed line through the treads of a stair that misses a floor is that same stair.
        const sameShaft =
          a.assumed !== b.assumed &&
          Math.min(a.x1, b.x1) - Math.max(a.x0, b.x0) >= 0.5 * Math.min(a.x1 - a.x0, b.x1 - b.x0) &&
          Math.min(a.z1, b.z1) - Math.max(a.z0, b.z0) >= 0.5 * Math.min(a.z1 - a.z0, b.z1 - b.z0);
        if (!sameShaft && vOverlap > Math.max(0.35, 0.25 * minSpan)) continue;
        const dx = Math.max(0, a.x0 - b.x1, b.x0 - a.x1);
        const dz = Math.max(0, a.z0 - b.z1, b.z0 - a.z1);
        if (Math.hypot(dx, dz) <= STAIR_ENCLOSURE_GAP) pieceParent[findPiece(p)] = findPiece(q);
      }
    }
    const remap = new Int32Array(pieces).fill(-1);
    let merged = 0;
    for (let p = 0; p < pieces; p += 1) {
      const r = findPiece(p);
      if (remap[r] < 0) remap[r] = merged++;
      remap[p] = remap[r];
    }
    mergedPieces = merged;
    for (let v = 0; v < n; v += 1) if (stairPiece[v] >= 0) stairPiece[v] = remap[stairPiece[v]];
  }

  // Steps inside one storey (no other storey reached
  // by that flight) never split a part, whatever their rise (1B, EX-2 A/B).
  const interiorStep = new Int32Array(n).fill(-1);
  const interiorStepPiece = new Uint8Array(Math.max(1, mergedPieces));
  const loosePiece = new Uint8Array(Math.max(1, mergedPieces));
  const pieceAdjIndoor = Array.from({ length: mergedPieces }, () => []);
  if (mergedPieces > 0) {
    const pieceStoreys = Array.from({ length: mergedPieces }, () => new Set());
    const foot = new Float64Array(mergedPieces).fill(Infinity);
    const lowestFloor = new Float64Array(mergedPieces).fill(Infinity);
    for (let v = 0; v < n; v += 1) {
      const p = stairPiece[v];
      if (p < 0) continue;
      foot[p] = Math.min(foot[p], graph.nodes[v * 3 + up] - lift);
      for (let k = indptr[v]; k < indptr[v + 1]; k += 1) {
        if (blocked && blocked[edgeIds[k]]) continue;
        const w = neighbours[k];
        if (storeyOf[w] >= 0) {
          // Count outdoor ground (`exterior`) when measuring the
          // storeys a flight reaches (an outside stair from storey 2 to outdoor
          // ground reaches 2 storeys), while never joining outdoor nodes into
          // indoor parts.
          pieceStoreys[p].add(storeyOf[w]);
          lowestFloor[p] = Math.min(lowestFloor[p], graph.nodes[w * 3 + up] - lift);
          if (!exterior?.[w] && !exitSet.has(w)) pieceAdjIndoor[p].push(w);
        }
      }
    }
    for (let p = 0; p < mergedPieces; p += 1) {
      if (pieceStoreys[p].size && foot[p] < lowestFloor[p] - LOOSE_FOOT_M) loosePiece[p] = 1;
      else if (pieceStoreys[p].size === 1) {
        interiorStepPiece[p] = 1;
        const [s] = pieceStoreys[p];
        for (let v = 0; v < n; v += 1) if (stairPiece[v] === p) interiorStep[v] = s;
      }
    }
  }

  // Separate indoor grouping for exit checks (SEP-3): parts of a
  // storey must not join through a final exit door or through outdoor ground,
  // while interior steps inside one storey stay connected. An inner fire door
  // in the exit list (touching >= 2 tentative indoor parts that each reach a
  // true 1-sided final exit door beyond it) does not split a hall in two and
  // is not counted as a separate final exit (SEP-3).
  const buildIndoorParent = (stopSet) => {
    const par = Int32Array.from({ length: n }, (_, i) => i);
    const find = (x) => {
      while (par[x] !== x) x = par[x] = par[par[x]];
      return x;
    };
    const ok = (v) => storeyOf[v] >= 0 && !exterior?.[v] && !stopSet.has(v);
    for (let u = 0; u < n; u += 1) {
      if (!ok(u)) continue;
      const su = storeyOf[u];
      for (let k = indptr[u]; k < indptr[u + 1]; k += 1) {
        const w = neighbours[k];
        if (w <= u || !ok(w) || storeyOf[w] !== su || (blocked && blocked[edgeIds[k]])) continue;
        par[find(u)] = find(w);
      }
    }
    for (let p = 0; p < mergedPieces; p += 1) {
      if (!interiorStepPiece[p] || pieceAdjIndoor[p].length < 2) continue;
      const first = pieceAdjIndoor[p][0];
      if (!ok(first)) continue;
      for (let i = 1; i < pieceAdjIndoor[p].length; i += 1) {
        const other = pieceAdjIndoor[p][i];
        if (ok(other)) par[find(first)] = find(other);
      }
    }
    return { find, ok };
  };

  const tentative = buildIndoorParent(exitSet);
  const touchedTentative = (d) => {
    const sd = storeyOf[d];
    const comps = new Set();
    // A door may open straight onto entrance steps: what those steps lead to is what it touches.
    const seenStep = new Set([d]);
    const q = [d];
    for (let head = 0; head < q.length; head += 1) {
      for (let k = indptr[q[head]]; k < indptr[q[head] + 1]; k += 1) {
        if (blocked && blocked[edgeIds[k]]) continue;
        const w = neighbours[k];
        if (interiorStep[w] === sd && storeyOf[w] < 0) {
          if (!seenStep.has(w)) {
            seenStep.add(w);
            q.push(w);
          }
        } else if (storeyOf[w] === sd && tentative.ok(w)) comps.add(tentative.find(w));
      }
    }
    return comps;
  };
  const touchesExterior = (d) => {
    for (let k = indptr[d]; k < indptr[d + 1]; k += 1) {
      if (blocked && blocked[edgeIds[k]]) continue;
      if (exterior[neighbours[k]]) return true;
    }
    return false;
  };
  const compsWithFinalExit = new Set();
  const exitTouched = new Map();
  for (const d of exitSet) {
    if (storeyOf[d] < 0) continue;
    const comps = touchedTentative(d);
    exitTouched.set(d, comps);
    if (comps.size === 1) for (const c of comps) compsWithFinalExit.add(c);
  }
  const innerFireExits = new Set();
  for (const [d, comps] of exitTouched) {
    if (comps.size >= 2 && !touchesExterior(d) && [...comps].every((c) => compsWithFinalExit.has(c))) {
      innerFireExits.add(d);
    }
  }
  const effectiveExitSet = innerFireExits.size ? new Set([...exitSet].filter((d) => !innerFireExits.has(d))) : exitSet;
  const finalIndoor = innerFireExits.size ? buildIndoorParent(effectiveExitSet) : tentative;
  const indoorComp = new Int32Array(n).fill(-1);
  for (let v = 0; v < n; v += 1) {
    if (finalIndoor.ok(v)) indoorComp[v] = finalIndoor.find(v);
  }

  // Exit entrances per storey: only the street-level storey is the level of
  // exit discharge; other storeys holding exterior fire-exit doors keep both
  // those doors and their stair entrances.
  const discharge = dischargeOf(effectiveExitSet, storeyOf, floors, streetElevation);
  // Open ground on that storey: a stair that comes down to it has led people out.
  const outside = (v) => Boolean(exterior[v]) && discharge.has(storeyOf[v]);
  const entrances = floors.map(() => new Map()); // node -> exit id
  for (const v of effectiveExitSet) if (storeyOf[v] >= 0) entrances[storeyOf[v]].set(v, `door ${v}`);

  const walkStoreyOf = (v) => (storeyOf[v] >= 0 ? storeyOf[v] : interiorStep[v]);

  // Discharge-storey pockets that cannot reach any discharge exit door on
  // their own storey, and which KIND_STAIR nodes actually lead by floors and
  // stairs to a final exit door without traversing through those pockets.
  const reachedByDoor = new Uint8Array(n);
  const queue = [];
  for (const s of discharge) {
    for (const v of entrances[s].keys()) {
      if (!reachedByDoor[v]) {
        reachedByDoor[v] = 1;
        queue.push(v);
      }
    }
  }
  for (let head = 0; head < queue.length; head += 1) {
    const u = queue[head];
    const su = walkStoreyOf(u);
    for (let k = indptr[u]; k < indptr[u + 1]; k += 1) {
      const w = neighbours[k];
      if (walkStoreyOf(w) !== su || reachedByDoor[w] || (blocked && blocked[edgeIds[k]])) continue;
      reachedByDoor[w] = 1;
      queue.push(w);
    }
  }
  const dischargePocket = new Uint8Array(n);
  for (let v = 0; v < n; v += 1) {
    if (discharge.has(storeyOf[v]) && !exterior?.[v] && !reachedByDoor[v]) dischargePocket[v] = 1;
  }

  const visited = new Uint8Array(n);
  const stairReachesExit = new Uint8Array(n);
  const exitQueue = [];
  for (const v of effectiveExitSet) {
    if (v >= 0 && v < n && !visited[v]) {
      visited[v] = 1;
      exitQueue.push(v);
    }
  }
  for (let v = 0; v < n; v += 1) {
    if (outside(v) && !visited[v]) {
      visited[v] = 1;
      exitQueue.push(v);
    }
  }
  for (let head = 0; head < exitQueue.length; head += 1) {
    const u = exitQueue[head];
    if (stairPiece[u] >= 0 && !interiorStepPiece[stairPiece[u]]) stairReachesExit[u] = 1;
    for (let k = indptr[u]; k < indptr[u + 1]; k += 1) {
      const w = neighbours[k];
      if (visited[w] || dischargePocket[w] || (blocked && blocked[edgeIds[k]])) continue;
      const kw = kinds[w];
      if (kw !== KIND_FLOOR && kw !== KIND_DOOR && kw !== KIND_STAIR) continue;
      visited[w] = 1;
      exitQueue.push(w);
    }
  }

  // On each non-discharge storey s, a stair piece p counts as an exit entrance
  // only if p reaches a final exit door or open ground without crossing storey s again AND
  // without relying on any OTHER stair piece q that also serves storey s
  // (P4-01 / 5A: an up-only stair that depends on the sole stair to ground
  // cannot be counted as a second exit on either storey). A stair may start on
  // an outdoor gallery: codeCheck credits it to the parts that open onto that.
  const stairAdjByStorey = floors.map(() => []);
  for (let v = 0; v < n; v += 1) {
    const s = storeyOf[v];
    if (s < 0 || discharge.has(s)) continue;
    for (let k = indptr[v]; k < indptr[v + 1]; k += 1) {
      const w = neighbours[k];
      if (stairPiece[w] >= 0 && !interiorStepPiece[stairPiece[w]] && !(blocked && blocked[edgeIds[k]])) {
        stairAdjByStorey[s].push([v, w]);
      }
    }
  }
  // A ramp down (or up) to another storey is entered where it leaves the flat floor.
  const ramps = rampRuns(graph, { storeyOf, indptr, neighbours, edgeIds, blocked, up, h0, h1 });
  const rampAdjByStorey = floors.map(() => []);
  const steepRamps = floors.map(() => 0);
  for (let v = 0; ramps && v < n; v += 1) {
    const s = storeyOf[v];
    if (s < 0 || discharge.has(s)) continue;
    for (let k = indptr[v]; k < indptr[v + 1]; k += 1) {
      const w = neighbours[k];
      if (storeyOf[w] < 0 || storeyOf[w] === s || (blocked && blocked[edgeIds[k]])) continue;
      const r = Math.max(ramps.rampOf[v], ramps.rampOf[w]);
      if (r < 0) continue;
      if (ramps.slopes[r] <= RAMP_EGRESS.slope * RAMP_EGRESS.tolerance) rampAdjByStorey[s].push([v, w, r]);
      else steepRamps[s] = Math.max(steepRamps[s], ramps.slopes[r]);
    }
  }
  const rampHead = (s, r, crossing) => {
    const head = [];
    for (let v = 0; v < n; v += 1) {
      if (storeyOf[v] !== s || ramps.rampOf[v] !== r) continue;
      for (let k = indptr[v]; k < indptr[v + 1]; k += 1) {
        const w = neighbours[k];
        if (storeyOf[w] !== s || ramps.rampOf[w] === r || graph.wallFace?.[w] || (blocked && blocked[edgeIds[k]])) continue;
        head.push(v);
        break;
      }
    }
    return head.length ? head : crossing;
  };

  const seen = new Int32Array(n).fill(-1);
  const bfs = new Int32Array(n);
  let stamp = 0;
  for (let s = 0; s < floors.length; s += 1) {
    const pairs = stairAdjByStorey[s];
    if (!pairs.length && !rampAdjByStorey[s].length) continue;
    const storeyPieces = new Set();
    const byPiece = new Map();
    for (const pair of pairs) {
      const p = stairPiece[pair[1]];
      storeyPieces.add(p);
      let list = byPiece.get(p);
      if (!list) {
        list = [];
        byPiece.set(p, list);
      }
      list.push(pair);
    }
    // Ramps are numbered after the stairs here.
    for (const [v, w, r] of rampAdjByStorey[s]) {
      const p = mergedPieces + r;
      if (!byPiece.has(p)) byPiece.set(p, []);
      byPiece.get(p).push([v, w]);
    }
    for (const [p, list] of byPiece) {
      stamp += 1;
      let tail = 0;
      let reachesExit = looseStairs && loosePiece[p] === 1;
      for (const [, w] of list) {
        if (seen[w] !== stamp) {
          seen[w] = stamp;
          bfs[tail++] = w;
        }
      }
      for (let head = 0; head < tail && !reachesExit; head += 1) {
        const u = bfs[head];
        for (let k = indptr[u]; k < indptr[u + 1]; k += 1) {
          const w = neighbours[k];
          if (seen[w] === stamp || dischargePocket[w] || (blocked && blocked[edgeIds[k]])) continue;
          if (walkStoreyOf(w) === s) continue;
          const pw = stairPiece[w];
          if (pw >= 0 && pw !== p && storeyPieces.has(pw)) continue;
          const kw = kinds[w];
          if (kw !== KIND_FLOOR && kw !== KIND_DOOR && kw !== KIND_STAIR) continue;
          if (effectiveExitSet.has(w) || outside(w)) {
            reachesExit = true;
            break;
          }
          seen[w] = stamp;
          bfs[tail++] = w;
        }
      }
      if (reachesExit && p < mergedPieces) {
        for (const [v] of list) entrances[s].set(v, `stair ${p}`);
      } else if (reachesExit) {
        for (const v of rampHead(s, p - mergedPieces, list.map(([u]) => u))) if (!entrances[s].has(v)) entrances[s].set(v, `ramp ${p - mergedPieces}`);
      }
    }
  }
  const waysAtOnce = separateWays({
    n, kinds, indptr, neighbours, edgeIds, blocked, storeyOf, floorComp, stairPiece, walkStoreyOf,
    closed: (v) => dischargePocket[v] === 1,
    inner: (p) => interiorStepPiece[p] === 1,
    ends: (v) => effectiveExitSet.has(v) || outside(v),
    looseEnd: (p) => looseStairs && loosePiece[p] === 1,
    rampOf: ramps?.rampOf ?? null,
  });

  return { storeyOf, floors, entrances, discharge, dischargePocket, floorComp, indoorComp, interiorStep, stairPiece, loosePiece, stairReachesExit, waysAtOnce, steepRamps, outdoor: exterior, unsure: settled.unsure, anyUnsure: settled.anyUnsure, indptr, neighbours, edgeIds, blocked };
}

/** The level of exit discharge: of the storeys that hold exit doors, the one nearest the street. */
function dischargeOf(exitNodes, storeyOf, floors, streetElevation) {
  const datum = Number.isFinite(streetElevation) ? streetElevation : 0;
  let best = -1;
  let bestDist = Infinity;
  for (const v of exitNodes) {
    const s = storeyOf[v];
    if (!(s >= 0)) continue;
    const d = Math.abs(floors[s] - datum);
    if (best < 0 || d < bestDist - 1e-6 || (Math.abs(d - bestDist) <= 1e-6 && s < best)) {
      best = s;
      bestDist = d;
    }
  }
  return new Set(best < 0 ? [] : [best]);
}

/**
 * Pure exit-count and separation rule for one storey (Sections A & B):
 * - Parts are indoor walkable components not joined through a final exit door
 *   or outdoor ground.
 * - Each part has the set of canonical physical exits its people can reach on
 *   that storey (door group merged at MERGE_M or stair, counted once each).
 * - Groups are connected components of parts that share any exit, directly or
 *   through a chain of parts.
 * - Every part needs enough exits for its own people and walk; every group
 *   needs enough distinct exits for all its people together and its longest
 *   walk. The single-exit allowance is tested on the group, not on the part.
 * - A part with people and no exit is "fail" if the storey has other exits it
 *   is walled off from, unless its area is under smallPocketM2 (10 m2), where
 *   it is "cannot tell" and named.
 * - So is a room under smallPocketM2 with a way out but fewer than its group
 *   needs: a WC opening straight onto a landing shares that stair with the
 *   hall beside it, but whether its one or two people need a second way out is
 *   not for the count to settle. The group must still have exits enough for all.
 * - Exit separation is judged only where two or more exits are required (never
 *   on a voluntary second door), measured against the diagonal of the whole
 *   group's floor area.
 * - `waysOf(ids)`: how many of these exits can be used at once. Two stairs
 *   that lead to one stair further down count as one exit, and are never the
 *   two that stand far enough apart.
 * - `gross()` gives how many times the counted area the gross floor is; asked
 *   only where the load is within a fifth of a limit the pass rests on.
 * - `needs`: also give each part `needs`, [the fewest, the most] exits its
 *   group needs, the most by the gross floor (the wheelchair audit asks it).
 */
export function judgeStoreyExits(
  rawParts,
  { exits = new Map(), rank = 0, sprinklered = false, limits = EGRESS_B, smallPocketM2 = 10, waysOf = (ids) => ids.length, gross = null, needs = false } = {},
) {
  const exitPos = exits instanceof Map ? exits : new Map(Object.entries(exits || {}));
  const single = rank === 0 || rank === -1 ? limits.singleExit.first : rank === 1 ? limits.singleExit.second : null;
  const singleTravelLimit = single ? (sprinklered ? limits.singleExit.sprinkleredTravel : single.travel) : 0;
  const fraction = sprinklered ? limits.separation.sprinklered : limits.separation.unsprinklered;
  const requiredFor = (occ) => (occ > 0 ? limits.exitsPerStorey.rows.find(([upTo]) => occ <= upTo)[1] : 0);
  /** The distance between the two exits farthest apart that can be used at once. */
  const farthest = (ids, ways) => {
    const at = ids.filter((id) => exitPos.has(id));
    if (ways === ids.length) return diagonal(at.map((id) => exitPos.get(id)));
    let best = 0;
    at.forEach((a, i) => at.slice(i + 1).forEach((b) => {
      if (waysOf([a, b]) > 1) best = Math.max(best, diagonal([exitPos.get(a), exitPos.get(b)]));
    }));
    return best;
  };
  // The load by the gross floor, where it may ask for more exits than there are; null where it does not.
  const byGross = (area, occupants, found, oneAllowed) => {
    const limitHere = oneAllowed ? single.occupants : limits.exitsPerStorey.rows.find(([upTo]) => occupants <= upTo)[0];
    if (!gross || area === null || !(occupants >= 0.8 * limitHere)) return null;
    const load = Math.ceil((area * gross()) / limits.occupantArea.value);
    const needed = oneAllowed && load <= single.occupants ? 1 : requiredFor(load);
    return found < needed ? { load, needed, limit: limitHere } : null;
  };

  const normalized = (rawParts || []).map((p, idx) => {
    const area = Number.isFinite(p.area) ? p.area : null;
    const occupants = Number.isFinite(p.occupants)
      ? p.occupants
      : area !== null && area > 0
        ? Math.ceil(area / limits.occupantArea.value)
        : 0;
    const exitSet = new Set(p.exitIds || []);
    const defaultName = area !== null ? `pocket #${idx + 1} (${area.toFixed(1)} m²)` : `part #${idx + 1}`;
    return {
      id: p.id ?? idx,
      name: p.name || defaultName,
      places: p.places ?? (p.points ? p.points.length : 0),
      area,
      occupants,
      maxTravel: Number.isFinite(p.maxTravel) ? p.maxTravel : 0,
      unreached: p.unreached || 0,
      exitSet,
      exitIds: [...exitSet],
      exits: waysOf([...exitSet]),
      points: p.points || [],
      groupId: -1,
      needed: 0,
      oneAllowed: false,
      exitsOk: true,
      status: "pass",
      diag: 0,
      apart: 0,
      sepReq: 0,
      sepOk: null,
    };
  });

  const withPeople = normalized.filter((p) => (p.area !== null ? p.area > 0 : p.occupants > 0));
  const activeParts = withPeople.length ? withPeople : normalized;

  if (!activeParts.length) {
    return {
      exits: 0,
      parts: [],
      groups: [],
      exitsCheck: {
        id: "exits",
        status: "pass",
        text: "0 exits for 0 occupants; 0 needed",
        clause: limits.exitsPerStorey.clause,
      },
      separationCheck: {
        id: "separation",
        status: "n/a",
        text: "fewer than two exits",
        clause: limits.separation.clause,
      },
    };
  }

  const storeyExitIds = new Set();
  for (const p of activeParts) for (const eid of p.exitSet) storeyExitIds.add(eid);
  const found = waysOf([...storeyExitIds]);

  // Bipartite connected components of parts sharing any canonical exit.
  const par = Int32Array.from({ length: activeParts.length }, (_, i) => i);
  const find = (x) => {
    while (par[x] !== x) x = par[x] = par[par[x]];
    return x;
  };
  const exitOwner = new Map();
  for (let i = 0; i < activeParts.length; i += 1) {
    for (const eid of activeParts[i].exitSet) {
      if (exitOwner.has(eid)) par[find(i)] = find(exitOwner.get(eid));
      else exitOwner.set(eid, i);
    }
  }

  const groupBuckets = new Map();
  const zeroExitParts = [];
  for (let i = 0; i < activeParts.length; i += 1) {
    const p = activeParts[i];
    if (p.exitSet.size === 0) {
      zeroExitParts.push(p);
      continue;
    }
    const r = find(i);
    let list = groupBuckets.get(r);
    if (!list) {
      list = [];
      groupBuckets.set(r, list);
    }
    list.push(p);
  }

  const groups = [];
  for (const memberParts of groupBuckets.values()) {
    const gIndex = groups.length;
    const gExitSet = new Set();
    let gMaxTravel = 0;
    let gUnreached = 0;
    let gPlaces = 0;
    const gPoints = [];
    const allHaveArea = memberParts.every((p) => p.area !== null);
    let gArea = 0;
    let gOccSum = 0;
    for (const p of memberParts) {
      p.groupId = gIndex;
      for (const eid of p.exitSet) gExitSet.add(eid);
      gMaxTravel = Math.max(gMaxTravel, p.maxTravel);
      gUnreached += p.unreached;
      gPlaces += p.places;
      if (allHaveArea) gArea += p.area;
      gOccSum += p.occupants;
      for (const pt of p.points) gPoints.push(pt);
    }
    const gOccupants = allHaveArea
      ? (gArea > 0 ? Math.ceil(gArea / limits.occupantArea.value) : 0)
      : gOccSum;
    const gExits = waysOf([...gExitSet]);
    // Single-exit allowance is tested on the group, not on the part (A.4).
    const gOneAllowed = Boolean(
      single && gOccupants > 0 && gOccupants <= single.occupants && gMaxTravel <= singleTravelLimit && !gUnreached,
    );
    const gNeeded = gOccupants > 0 ? (gOneAllowed ? 1 : requiredFor(gOccupants)) : 0;
    const gExitsOk = gExits >= gNeeded;

    const gSpots = [...gExitSet].map((id) => exitPos.get(id)).filter(Boolean);
    // Separation judged only where >= 2 exits are required, on the whole group
    // (B.1, B.2) AND on every individual part that needs >= 2 exits (K2).
    const sepJudged = gNeeded >= 2 && gExits >= 2 && gSpots.length >= 2 && gPoints.length >= 2;
    const gDiag = sepJudged ? diagonal(gPoints) : 0;
    const gApart = sepJudged ? farthest([...gExitSet], gExits) : 0;
    const gSepReq = sepJudged ? fraction * gDiag : 0;
    const gSepOk = sepJudged ? gApart >= gSepReq : null;

    for (const p of memberParts) {
      p.oneAllowed = gOneAllowed;
      p.needed = p.occupants > 0 ? (gOneAllowed ? 1 : requiredFor(p.occupants)) : 0;
      p.exitsOk = p.exits >= p.needed;
      p.status = p.exitsOk ? "pass" : p.area !== null && p.area < smallPocketM2 ? "cannot tell" : "fail";
      const pSpots = [...p.exitSet].map((id) => exitPos.get(id)).filter(Boolean);
      const pSepJudged = p.needed >= 2 && p.exits >= 2 && pSpots.length >= 2 && p.points.length >= 2;
      p.sepJudged = pSepJudged;
      p.diag = pSepJudged ? diagonal(p.points) : 0;
      p.apart = pSepJudged ? farthest(p.exitIds, p.exits) : 0;
      p.sepReq = pSepJudged ? fraction * p.diag : 0;
      p.sepOk = pSepJudged ? p.apart >= p.sepReq : null;
    }

    groups.push({
      id: gIndex,
      parts: memberParts,
      places: gPlaces,
      area: allHaveArea ? gArea : null,
      occupants: gOccupants,
      exitIds: [...gExitSet],
      exits: gExits,
      needed: gNeeded,
      oneAllowed: gOneAllowed,
      maxTravel: gMaxTravel,
      unreached: gUnreached,
      exitsOk: gExitsOk,
      byGross: gExitsOk ? byGross(allHaveArea ? gArea : null, gOccupants, gExits, gOneAllowed) : null,
      sepJudged,
      diag: gDiag,
      apart: gApart,
      sepReq: gSepReq,
      sepOk: gSepOk,
    });
  }

  // Zero-exit parts (A.5): "fail" if walled off from other exits on the storey
  // (or if the storey has no exits at all), unless under 10 m2 where "cannot
  // tell" and named.
  for (const p of zeroExitParts) {
    if (!(p.occupants > 0)) continue;
    p.oneAllowed = false;
    p.needed = requiredFor(p.occupants);
    p.exitsOk = false;
    if (found > 0 && p.area !== null && p.area < smallPocketM2) {
      p.status = "cannot tell";
    } else {
      p.status = "fail";
    }
  }

  const allHaveArea = activeParts.every((p) => p.area !== null);
  const totalArea = allHaveArea ? activeParts.reduce((a, p) => a + p.area, 0) : null;
  const totalOccupants = allHaveArea
    ? (totalArea > 0 ? Math.ceil(totalArea / limits.occupantArea.value) : 0)
    : activeParts.reduce((a, p) => a + p.occupants, 0);

  const failedGroups = groups.filter((g) => !g.exitsOk);
  const failedParts = activeParts.filter((p) => p.status === "fail");
  const cannotTellParts = activeParts.filter((p) => p.status === "cannot tell");
  const anyUnreachedInGroup = groups.some((g) => g.unreached > 0);
  const multiPart = activeParts.length > 1;
  const oneAllowedAny = groups.some((g) => g.oneAllowed);

  let exitsStatus;
  let exitsText;
  if (found === 0 && totalOccupants > 0) {
    exitsStatus = "fail";
    const need = single && totalOccupants <= single.occupants ? 1 : requiredFor(totalOccupants);
    exitsText = multiPart
      ? `0 exits for at least ${totalOccupants} occupants across ${activeParts.length} parts`
      : `0 exits for at least ${totalOccupants} occupants; ${need} needed`;
  } else if (failedGroups.length > 0 || failedParts.length > 0) {
    exitsStatus = "fail";
    if (!multiPart && groups.length === 1) {
      const g = groups[0];
      exitsText = `${g.exits} exit${g.exits === 1 ? "" : "s"} for at least ${g.occupants} occupants; ${g.needed} needed${g.oneAllowed ? " (one is allowed here)" : ""}`;
    } else if (failedGroups.length > 0) {
      const worst = failedGroups
        .slice()
        .sort((a, b) => (b.needed - b.exits) - (a.needed - a.exits) || b.occupants - a.occupants)[0];
      exitsText = `${found} exit${found === 1 ? "" : "s"} across ${activeParts.length} parts (${groups.length} exit group${groups.length === 1 ? "" : "s"}); group of ${worst.parts.length} part${worst.parts.length === 1 ? "" : "s"} has ${worst.exits} exit${worst.exits === 1 ? "" : "s"} for at least ${worst.occupants} occupants (${worst.needed} needed)`;
    } else {
      const shortInGroup = failedParts.filter((p) => p.exits > 0);
      const walledOff = failedParts.filter((p) => p.exits === 0);
      if (shortInGroup.length > 0) {
        const worst = shortInGroup
          .slice()
          .sort((a, b) => (b.needed - b.exits) - (a.needed - a.exits) || b.occupants - a.occupants)[0];
        exitsText = `${found} exit${found === 1 ? "" : "s"} across ${activeParts.length} parts; ${shortInGroup.length} part${shortInGroup.length === 1 ? "" : "s"} short (worst has ${worst.exits} exit${worst.exits === 1 ? "" : "s"} for at least ${worst.occupants} occupants, ${worst.needed} needed)`;
      } else {
        const names = walledOff.slice(0, 3).map((p) => p.name).join(", ");
        exitsText = `${found} exit${found === 1 ? "" : "s"} across ${activeParts.length} parts; ${walledOff.length} walled-off part${walledOff.length === 1 ? "" : "s"} (${names}) reach${walledOff.length === 1 ? "es" : ""} no exit`;
      }
    }
  } else if (cannotTellParts.length > 0 || anyUnreachedInGroup) {
    exitsStatus = "cannot tell";
    if (cannotTellParts.length > 0) {
      const named = (list) => list.slice(0, 4).map((p) => p.name).join(", ");
      const cutOff = cannotTellParts.filter((p) => p.exits === 0);
      const oneWay = cannotTellParts.filter((p) => p.exits > 0);
      const why = [];
      if (cutOff.length) why.push(`${named(cutOff)} (under ${smallPocketM2} m², reaches no exit on the graph)`);
      if (oneWay.length) why.push(`${named(oneWay)} (under ${smallPocketM2} m², has one way out, shared with other parts)`);
      exitsText = `${found} exit${found === 1 ? "" : "s"} across ${activeParts.length} parts; cannot tell for ${why.join("; ")}`;
    } else {
      exitsText = `${found} exit${found === 1 ? "" : "s"} across ${activeParts.length} parts; some places reach no exit on the graph`;
    }
  } else if (groups.some((g) => g.byGross)) {
    exitsStatus = "cannot tell";
    const g = groups.find((x) => x.byGross);
    const { load, needed, limit } = g.byGross;
    exitsText = `${g.exits} exit${g.exits === 1 ? "" : "s"} for at least ${g.occupants} occupants on the walkable floor${multiPart ? ` of ${g.parts.length} part${g.parts.length === 1 ? "" : "s"}` : ""}, about ${load} with the floor under partitions and along the walls, which the codes count too; above ${limit}, ${needed} are needed`;
  } else {
    exitsStatus = "pass";
    if (!multiPart && groups.length === 1) {
      const g = groups[0];
      exitsText = `${g.exits} exit${g.exits === 1 ? "" : "s"} for at least ${g.occupants} occupants; ${g.needed} needed${g.oneAllowed ? " (one is allowed here)" : ""}`;
    } else {
      exitsText = `${found} exit${found === 1 ? "" : "s"} across ${activeParts.length} parts (${groups.length} exit group${groups.length === 1 ? "" : "s"}); every part and group meets its exit requirement`;
    }
  }

  if (found < storeyExitIds.size) {
    exitsText += `; ${storeyExitIds.size} ways lead off this storey, but ${found === 1 ? "they all share one stair or ramp" : "some share a stair or ramp"} further on, so they count as ${found}`;
  }

  const exitsCheck = {
    id: "exits",
    status: exitsStatus,
    text: exitsText,
    clause: oneAllowedAny || found < 2 || multiPart
      ? `${limits.exitsPerStorey.clause}; ${limits.singleExit.clause}`
      : limits.exitsPerStorey.clause,
  };

  const sepCandidates = [];
  for (const g of groups) {
    if (g.sepJudged) {
      const label = g.parts.length === 1 ? g.parts[0].name : `exit group #${g.id + 1} (${g.parts.length} parts)`;
      sepCandidates.push({
        kind: g.parts.length === 1 ? "part" : "group",
        label,
        diag: g.diag,
        apart: g.apart,
        sepReq: g.sepReq,
        sepOk: g.sepOk,
      });
    }
    if (g.parts.length > 1) {
      for (const p of g.parts) {
        if (p.sepJudged) {
          sepCandidates.push({
            kind: "part",
            label: p.name,
            diag: p.diag,
            apart: p.apart,
            sepReq: p.sepReq,
            sepOk: p.sepOk,
          });
        }
      }
    }
  }
  const sepGroups = groups.filter((g) => g.sepJudged);
  const hasVoluntaryExtra = groups.some((g) => g.exits >= 2 && g.needed < 2);
  let separationCheck;
  if (!sepCandidates.length) {
    separationCheck = {
      id: "separation",
      status: "n/a",
      text: hasVoluntaryExtra
        ? "only one exit is required here (voluntary extra doors are not judged)"
        : groups.length > 1
          ? "no exit group requires two or more exits"
          : "fewer than two exits",
      clause: limits.separation.clause,
    };
  } else {
    const failedSep = sepCandidates.filter((c) => !c.sepOk);
    const rep = (failedSep.length ? failedSep : sepCandidates)
      .slice()
      .sort((a, b) => (b.sepReq - b.apart) - (a.sepReq - a.apart))[0];
    const baseText = `exits ${rep.apart.toFixed(1)} m apart; ${rep.sepReq.toFixed(1)} m needed (${sprinklered ? "1/3" : "1/2"} of the ${rep.diag.toFixed(1)} m diagonal)`;
    const suffix = failedSep.length
      ? multiPart
        ? ` (failed for ${rep.label})`
        : ""
      : groups.length > 1
        ? ` (checked per exit group across ${sepGroups.length} group${sepGroups.length === 1 ? "" : "s"})`
        : "";
    separationCheck = {
      id: "separation",
      status: failedSep.length ? "fail" : "pass",
      text: baseText + suffix,
      clause: limits.separation.clause,
    };
  }

  // Return public part summaries without internal Set / raw point arrays.
  const needsOf = (g) => [g.needed, byGross(g.area, g.occupants, 0, g.oneAllowed)?.needed ?? g.needed];
  const outParts = activeParts.map((p) => ({
    ...(needs ? { needs: needsOf(p.groupId >= 0 ? groups[p.groupId] : p) } : {}),
    id: p.id,
    name: p.name,
    places: p.places,
    area: p.area,
    occupants: p.occupants,
    maxTravel: p.maxTravel,
    unreached: p.unreached,
    exitIds: p.exitIds,
    exits: p.exits,
    groupId: p.groupId,
    needed: p.needed,
    oneAllowed: p.oneAllowed,
    exitsOk: p.exitsOk,
    status: p.status,
    diag: p.diag,
    apart: p.apart,
    sepReq: p.sepReq,
    sepOk: p.sepOk,
  }));
  const outGroups = groups.map((g) => ({
    id: g.id,
    partIds: g.parts.map((p) => p.id),
    places: g.places,
    area: g.area,
    occupants: g.occupants,
    exitIds: g.exitIds,
    exits: g.exits,
    needed: g.needed,
    oneAllowed: g.oneAllowed,
    maxTravel: g.maxTravel,
    unreached: g.unreached,
    exitsOk: g.exitsOk,
    sepJudged: g.sepJudged,
    diag: g.diag,
    apart: g.apart,
    sepReq: g.sepReq,
    sepOk: g.sepOk,
  }));

  return { exits: found, parts: outParts, groups: outGroups, exitsCheck, separationCheck };
}

/** Square metres, short. */
const m2 = (a) => `${a < 10 ? a.toFixed(1) : Math.round(a)} m\u00b2`;

/**
 * Why an assumed stair is not known to be one, with up to two of their names:
 * the model draws a stair whose treads do not join the floors, or only names one.
 */
function assumedStairText(cores) {
  const stairs = (cores || []).filter((c) => c.kind === "stair" && c.linked > 0);
  const drawn = stairs.filter((c) => (c.sources || []).some((s) => /^IfcStair/.test(s)));
  const names = [...new Set(stairs.map((c) => c.names?.[0]).filter(Boolean))].slice(0, 2).join(", ");
  const what = !stairs.length || (drawn.length && drawn.length < stairs.length)
    ? "a stair it needs has no treads in the model that join the floors"
    : drawn.length
      ? "a stair it needs is drawn, but not with treads that join the floors"
      : "the model only names a stair here and draws none";
  return `${what}, so the app assumed one${names ? ` (${names})` : ""}`;
}

/**
 * The code check of a model: of its building, or of each building in it when
 * they stand on different levels (buildings.js).
 */
export function codeCheck(graph, opts = {}) {
  const { exits = [], levels = [] } = opts;
  const up = upIndex(graph.upAxis || "y");
  const split = separateBuildings(graph, { exits, h0: up === 0 ? 1 : 0, h1: up === 2 ? 1 : 2 });
  const whole = checkBuilding(graph, opts);
  const storeyOf = split && storeysOf(graph, levels), floors = sortedFloors(levels);
  if (!split || oneStreetLevel(graph, split, { exits, storeyOf, floors, streetElevation: opts.streetElevation ?? null })) return whole;
  // Buildings on different levels in one file: each by its own street level, storeys and height.
  const storeys = [], missing = [], buildings = [];
  const travel = new Float64Array(whole.travel.length).fill(Infinity);
  const needs = whole.needs && [new Uint8Array(travel.length), new Uint8Array(travel.length)];
  for (let k = 0; k < split.count; k += 1) {
    const own = buildingGraph(graph, split, k, { exits, doubtfulExits: opts.doubtfulExits, levels: floors, storeyOf, up });
    const r = checkBuilding(own.graph, { ...opts, exits: own.exits, doubtfulExits: own.doubtfulExits, levels: own.levels });
    const name = `Building ${k + 1}`;
    for (const s of r.storeys) storeys.push({ ...s, index: storeys.length, name: `${name}, ${s.name}`, building: k + 1 });
    for (const m of r.missing) missing.push({ ...m, building: k + 1, text: `${name}: ${m.text}` });
    buildings.push(r.building);
    own.places.forEach((v, i) => {
      travel[v] = r.travel[i];
      needs?.forEach((a, j) => (a[v] = r.needs[j][i]));
    });
  }
  const tallest = buildings.reduce((a, b) => (b.height > a.height ? b : a));
  return {
    ...whole,
    ...(needs ? { needs } : {}),
    storeys,
    missing,
    travel,
    building: {
      ...tallest,
      highRiseOpen: !tallest.highRise && buildings.some((b) => b.highRiseOpen),
      sprinklers: sprinklersOfAll(buildings),
      text: `the model holds ${split.count} separate buildings, with no floor within about ${APART_M} m of each other, and each is judged by itself; ${buildings.map((b, k) => `Building ${k + 1}: ${b.text}`).join("; ")}`,
    },
  };
}

/** The strictest sprinkler answer of several buildings, with the buildings it is for. */
function sprinklersOfAll(buildings) {
  const status = ["fail", "cannot tell", "pass", "n/a"].find((x) => buildings.some((b) => b.sprinklers.status === x));
  const text = buildings.flatMap((b, k) => (b.sprinklers.status === status ? [`Building ${k + 1}: ${b.sprinklers.text}`] : [])).join("; ");
  return { ...buildings.find((b) => b.sprinklers.status === status).sprinklers, text };
}

/** Whether every storey of every building keeps its place, counted from one street level for all of them. */
function oneStreetLevel(graph, { count, of }, { exits, storeyOf, floors, streetElevation }) {
  const own = Array.from({ length: count }, () => new Set());
  for (let v = 0; v < of.length; v += 1) if (storeyOf[v] >= 0 && (graph.kinds?.[v] ?? KIND_FLOOR) === KIND_FLOOR) own[of[v]].add(storeyOf[v]);
  const places = (set, doors) => {
    const list = [...set].sort((a, b) => a - b);
    const ground = list.indexOf([...dischargeOf(doors, storeyOf, floors, streetElevation)][0]);
    return new Map(list.map((s, i) => [s, i - ground]));
  };
  const all = places(new Set(own.flatMap((set) => [...set])), exits);
  return own.every((set, k) => [...places(set, exits.filter((v) => of[v] === k))].every(([s, i]) => all.get(s) === i));
}

/**
 * The code check of one building, judged each way the model can be read
 * (exitEntrances: floor in no IfcSpace, stairs with no floor at the foot,
 * stairs the app assumed; and doors that may lead out or not,
 * exitEvidence.js). A check that comes out the same every way stands; one that
 * does not is "cannot tell", and says why. Figures are those of the first
 * reading: that floor indoors, those stairs exits, those doors not.
 */
function checkBuilding(graph, opts) {
  const first = judgeReading(graph, opts, {});
  const { unsureArea, looseCount } = first.open;
  delete first.open;
  const readings = [];
  const floorOpen = unsureArea.some((a) => a > 0);
  const stairOpen = looseCount.some((c) => c > 0);
  const counted = new Set(opts.exits || []);
  const doubtful = (opts.doubtfulExits || []).filter((d) => !counted.has(d.node));
  const both = (open) => (open ? [false, true] : [false]);
  for (const door of both(doubtful.length > 0)) {
    for (const assumed of both(Boolean(graph.assumed?.some((a) => a)))) {
      for (const stair of both(stairOpen)) {
        for (const floor of both(floorOpen)) if (floor || stair || assumed || door) readings.push({ floor, stair, assumed, door });
      }
    }
  }
  if (!readings.length) return first;
  const withDoors = { ...opts, exits: [...counted, ...doubtful.map((d) => d.node)], exitDoors: [...(opts.exitDoors || []), ...doubtful.map((d) => d.door).filter(Boolean)] };
  let narrow = false;
  const others = readings.map((r) => {
    const other = judgeReading(graph, r.door ? withDoors : opts, { unsureOutdoors: r.floor, looseStairs: !r.stair, assumedStairs: !r.assumed });
    if (r.door && other.doors.status === "fail") narrow = true;
    // A place judged in both readings: the fewest exits either asks for, and the most.
    other.needs?.[1].forEach((most, v) => {
      if (!most) return;
      first.needs[0][v] = Math.min(first.needs[0][v] || most, other.needs[0][v]);
      first.needs[1][v] = Math.max(first.needs[1][v], most);
    });
    return { ...r, sprinklers: other.building.sprinklers.status, storeys: new Map(other.storeys.map((s) => [s.index, s])) };
  });
  // Wide enough without those doors, and some of them are not.
  if (narrow && first.doors.status === "pass") {
    first.doors.status = "cannot tell";
    first.doors.text = `${first.doors.text}; cannot tell: ${doubtfulText(doubtful)}, and some are too narrow`;
  }
  const storeyOf = doubtful.length ? storeysOf(graph, opts.levels) : null;
  const water = first.building.sprinklers;
  const dry = others.filter((o) => o.sprinklers !== "fail");
  if (water.status === "fail" && dry.length) {
    water.status = "cannot tell";
    water.text = `sprinklers may be required: ${water.why}; ${dry.some((o) => o.floor && !o.door) ? "some of the floor up there is in no IfcSpace and may be outdoors" : doubtfulText(doubtful)}`;
  }
  const failsSomewhere = (s) => Boolean(s) && s.checks.some((c) => c.status === "fail");
  for (const s of first.storeys) {
    // Failing every way, if not always on the same check, is failing.
    const alwaysFails = failsSomewhere(s) && others.every((o) => failsSomewhere(o.storeys.get(s.index)));
    for (const c of s.checks) {
      if (c.status === "cannot tell" || (c.status === "fail" && alwaysFails)) continue;
      const differs = others.filter((o) => {
        const there = o.storeys.get(s.index);
        const other = there?.checks.find((x) => x.id === c.id)?.status;
        // A storey with no indoor floor in that reading has nothing to fail there.
        if (!there) return c.status === "fail";
        if (other === undefined) return false;
        return (c.status === "fail") !== (other === "fail") || other === "cannot tell";
      });
      if (!differs.length) continue;
      // What the check turns on: the readings that change it with the fewest things read the other way.
      const turned = (o) => Number(o.floor) + Number(o.stair) + Number(o.assumed) + Number(o.door);
      const fewest = Math.min(...differs.map(turned));
      const by = differs.filter((o) => turned(o) === fewest);
      const why = [];
      if (by.some((o) => o.floor)) {
        const here = unsureArea[s.index] > 0;
        const area = here ? unsureArea[s.index] : unsureArea.reduce((a, b) => a + b, 0);
        why.push(`${m2(area)} of floor ${here ? "here" : "on other storeys"} is in no IfcSpace and may be indoors or outdoors`);
      }
      if (by.some((o) => o.stair)) why.push("a stair has no floor at its foot in the model");
      if (by.some((o) => o.assumed)) why.push(assumedStairText(graph.cores));
      if (by.some((o) => o.door)) why.push(doubtfulText(doubtful, storeyOf, s.index));
      c.status = "cannot tell";
      c.text = `${c.text}; cannot tell: ${why.join(", and ")}`;
    }
  }
  return first;
}

/** One reading of the model, judged. `open`: per storey, the floor (m2) and the stairs the model leaves open. */
function judgeReading(graph, { exits = [], levels = [], storeyNames = [], exitDoors = [], sprinklered = false, useWalls = true, streetElevation = null, needs = false } = {}, reading = {}) {
  const L = EGRESS_B;
  const n = graph.nodes.length / 3;
  const up = upIndex(graph.upAxis || "y");
  const kinds = graph.kinds || new Uint8Array(n);
  const lengths = edgeLengths(graph);
  const limit = sprinklered ? L.travel.sprinklered : L.travel.unsprinklered;
  const { storeyOf, floors, entrances, discharge, dischargePocket, indoorComp, interiorStep, stairPiece, loosePiece, stairReachesExit, waysAtOnce, steepRamps, outdoor, unsure, indptr, neighbours, edgeIds, blocked } = exitEntrances(graph, { exits, levels, useWalls, streetElevation, ...reading });
  const walkStoreyOf = (v) => (storeyOf[v] >= 0 ? storeyOf[v] : interiorStep[v]);

  // Walking distance on each storey to its nearest exit entrance (Dijkstra from all of them).
  const travel = new Float64Array(n).fill(Infinity);
  const nearest = new Array(n).fill(null);
  const heap = [];
  const push = (d, v) => {
    heap.push([d, v]);
    let i = heap.length - 1;
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (heap[p][0] <= heap[i][0]) break;
      [heap[p], heap[i]] = [heap[i], heap[p]];
      i = p;
    }
  };
  const pop = () => {
    const top = heap[0];
    const last = heap.pop();
    if (heap.length) {
      heap[0] = last;
      let i = 0;
      for (;;) {
        const l = 2 * i + 1, r = l + 1;
        let m = i;
        if (l < heap.length && heap[l][0] < heap[m][0]) m = l;
        if (r < heap.length && heap[r][0] < heap[m][0]) m = r;
        if (m === i) break;
        [heap[m], heap[i]] = [heap[i], heap[m]];
        i = m;
      }
    }
    return top;
  };
  const seed = (v, id) => {
    travel[v] = 0;
    nearest[v] = id;
    push(0, v);
  };
  const spread = () => {
    while (heap.length) {
      const [d, v] = pop();
      if (d > travel[v]) continue;
      const sv = walkStoreyOf(v);
      for (let k = indptr[v]; k < indptr[v + 1]; k += 1) {
        const w = neighbours[k];
        if (walkStoreyOf(w) !== sv || (blocked && blocked[edgeIds[k]])) continue;
        const nd = d + lengths[edgeIds[k]];
        if (nd < travel[w]) {
          travel[w] = nd;
          nearest[w] = nearest[v];
          push(nd, w);
        }
      }
    }
  };
  for (const map of entrances) for (const [v, id] of map) seed(v, id);
  spread();
  // On the discharge storey, a pocket that reaches no exit door on the storey
  // leaves by a stair only if that stair leads by stairs and floors to a final
  // exit door; otherwise the pocket stays unreached ("Cannot tell").
  for (const s of discharge) {
    for (let v = 0; v < n; v += 1) {
      if (!dischargePocket[v] || storeyOf[v] !== s || Number.isFinite(travel[v])) continue;
      for (let k = indptr[v]; k < indptr[v + 1]; k += 1) {
        const w = neighbours[k];
        if (stairPiece[w] >= 0 && stairReachesExit[w] && !(blocked && blocked[edgeIds[k]])) {
          entrances[s].set(v, `stair ${stairPiece[w]}`);
          seed(v, `stair ${stairPiece[w]}`);
        }
      }
    }
  }
  spread();
  // The walks out without the links the grid could only draw through a wall (lattice.js throughWall); null: it has none.
  const sound = useWalls && graph.throughWall ? withoutWallLinks(graph, { ways: entrances.flatMap((map) => [...map.keys()]), storeyOf: walkStoreyOf, blocked }) : null;

  // Per storey. Rank is counted over non-empty storeys only, so an empty level
  // in `levels` (such as a roof/footing datum or filtered landing) never shifts
  // real upper storeys out of single-exit eligibility. Outdoor ground is not an
  // indoor floor to judge, but a storey it stands on still counts in the rank:
  // over an open ground floor, the storey above is still the second.
  const cell = (graph.spacing || 0.5) ** 2;
  const storeyNodes = floors.map(() => []);
  const hasFloor = new Uint8Array(floors.length);
  const unsureArea = new Float64Array(floors.length);
  const looseCount = floors.map(() => new Set());
  const needsAt = needs ? [new Uint8Array(n), new Uint8Array(n)] : null; // by node, the fewest and the most exits its part needs
  for (let v = 0; v < n; v += 1) {
    const s = storeyOf[v];
    if (s < 0) continue;
    for (let k = indptr[v]; k < indptr[v + 1]; k += 1) {
      const p = stairPiece[neighbours[k]];
      if (p >= 0 && loosePiece[p] && !discharge.has(s) && !(blocked && blocked[edgeIds[k]])) looseCount[s].add(p);
    }
    if (kinds[v] !== KIND_FLOOR) continue;
    hasFloor[s] = 1;
    if (unsure[v]) unsureArea[s] += nodeAreaWeight(graph, v) * cell;
    if (!outdoor[v]) storeyNodes[s].push(v);
  }
  const activeStoreys = [];
  for (let s = 0; s < floors.length; s += 1) {
    if (storeyNodes[s].length) activeStoreys.push(s);
  }
  const groundIndex = discharge.size ? Math.min(...discharge) : (activeStoreys[0] ?? 0);
  const ranked = floors.map((_, s) => s).filter((s) => storeyNodes[s].length || (hasFloor[s] && s >= groundIndex) || (discharge.size && s === groundIndex));
  const groundPos = Math.max(0, ranked.indexOf(groundIndex));
  // Floor that is in the model and not on the graph (lostFloor.js): on a judged
  // storey it is said there; a level with nothing else on it is a storey this
  // check could not judge, and still counts in the rank and the height.
  const lostOn = new Map();
  const missing = [];
  for (const level of lostLevels(graph.lost)) {
    const s = activeStoreys.reduce((b, k) => (Math.abs(floors[k] - level.height) <= 0.6 && (b < 0 || Math.abs(floors[k] - level.height) < Math.abs(floors[b] - level.height)) ? k : b), -1);
    if (s >= 0) lostOn.set(s, (lostOn.get(s) || 0) + level.area);
    else missing.push(level);
  }
  const groundLevel = floors[groundIndex] ?? 0;
  const missingBetween = (h) => missing.filter((m) => (h > groundLevel ? m.height > groundLevel + 0.6 && m.height < h : m.height < groundLevel - 0.6 && m.height > h)).length;
  const h0 = up === 0 ? 1 : 0;
  const h1 = up === 2 ? 1 : 2;
  const canonicalizeExits = (entries, partsByRawId = null) => {
    const where = new Map();
    for (const [v, id] of entries) {
      const p = where.get(id) || { x: 0, z: 0, k: 0 };
      p.x += graph.nodes[v * 3 + h0];
      p.z += graph.nodes[v * 3 + h1];
      p.k += 1;
      where.set(id, p);
    }
    const rawList = [...where.entries()].map(([id, p]) => ({ id, x: p.x / p.k, z: p.z / p.k }));
    const par = Int32Array.from({ length: rawList.length }, (_, i) => i);
    const find = (x) => {
      while (par[x] !== x) x = par[x] = par[par[x]];
      return x;
    };
    // Merge two exits closer than MERGE_M only when at least
    // one indoor part touches both; doors or stairs of walled-apart parts stay
    // separate exits and never join the parts into one group.
    const sharesPart = (idA, idB) => {
      if (!partsByRawId) return true;
      const a = partsByRawId.get(idA);
      const b = partsByRawId.get(idB);
      if (!a || !b || !a.size || !b.size) return false;
      for (const c of a) if (b.has(c)) return true;
      return false;
    };
    for (let i = 0; i < rawList.length; i += 1) {
      for (let j = i + 1; j < rawList.length; j += 1) {
        if (
          Math.hypot(rawList[i].x - rawList[j].x, rawList[i].z - rawList[j].z) < MERGE_M &&
          sharesPart(rawList[i].id, rawList[j].id)
        ) {
          par[find(i)] = find(j);
        }
      }
    }
    const clusters = new Map();
    for (let i = 0; i < rawList.length; i += 1) {
      const r = find(i);
      let list = clusters.get(r);
      if (!list) {
        list = [];
        clusters.set(r, list);
      }
      list.push(rawList[i]);
    }
    const canonicalExits = new Map();
    const rawToCanonical = new Map();
    let idx = 0;
    for (const list of clusters.values()) {
      const cid = `exit-${idx++}`;
      const cx = list.reduce((a, q) => a + q.x, 0) / list.length;
      const cz = list.reduce((a, q) => a + q.z, 0) / list.length;
      canonicalExits.set(cid, [cx, cz]);
      for (const item of list) rawToCanonical.set(item.id, cid);
    }
    return { canonicalExits, rawToCanonical };
  };
  // Collect the distinct indoor parts touched by an entrance node on storey s
  // (without merging across final exit doors or outdoor ground).
  const galleries = new Map(); // outdoor node -> the parts its gallery serves
  const partsOnGallery = (v, s) => {
    if (galleries.has(v)) return galleries.get(v);
    const comps = new Set();
    const q = [v];
    galleries.set(v, comps);
    for (let head = 0; head < q.length; head += 1) {
      for (let k = indptr[q[head]]; k < indptr[q[head] + 1]; k += 1) {
        if (blocked && blocked[edgeIds[k]]) continue;
        const w = neighbours[k];
        if (storeyOf[w] !== s) continue;
        // An exit door onto the gallery is already that part's exit: not counted again by the stair.
        if (indoorComp[w] >= 0) comps.add(indoorComp[w]);
        else if (outdoor[w] && !galleries.has(w)) {
          galleries.set(w, comps);
          q.push(w);
        }
      }
    }
    return comps;
  };
  const touchedIndoorParts = (v, s) => {
    if (indoorComp[v] >= 0) return [indoorComp[v]];
    if (outdoor[v]) return [...partsOnGallery(v, s)];
    const comps = new Set();
    const seenDoor = new Set([v]);
    const q = [v];
    let doorsPassed = 1;
    for (let head = 0; head < q.length; head += 1) {
      const u = q[head];
      for (let k = indptr[u]; k < indptr[u + 1]; k += 1) {
        if (blocked && blocked[edgeIds[k]]) continue;
        const w = neighbours[k];
        // Entrance steps inside the storey: the door opens onto what they lead to.
        const onSteps = storeyOf[w] < 0 && interiorStep[w] === s;
        if (onSteps && !seenDoor.has(w)) {
          seenDoor.add(w);
          q.push(w);
        }
        if (storeyOf[w] !== s || outdoor[w]) continue;
        if (indoorComp[w] >= 0) comps.add(indoorComp[w]);
        else if (kinds[w] === KIND_DOOR && !seenDoor.has(w) && doorsPassed < 16) {
          doorsPassed += 1;
          seenDoor.add(w);
          q.push(w);
        }
      }
    }
    return [...comps];
  };

  const rawPartsByStorey = floors.map(() => null);
  const grossOf = [];
  const storeys = activeStoreys.map((s) => {
    const elevation = floors[s];
    const nodes = storeyNodes[s];
    let area = 0;
    for (const v of nodes) area += nodeAreaWeight(graph, v) * cell;
    const occupants = Math.ceil(area / L.occupantArea.value);
    let maxTravel = 0, over = 0, unreached = 0;
    for (const v of nodes) {
      if (!Number.isFinite(travel[v])) unreached += 1;
      else {
        maxTravel = Math.max(maxTravel, travel[v]);
        if (travel[v] > limit) over += 1;
      }
    }
    // One exit is allowed only on the discharge storey, first basement, or
    // second storey above discharge, for few people and short travel.
    // 0: discharge; -1: first basement; 1: second storey above discharge
    const place = ranked.indexOf(s) - groundPos;
    const rank = place + Math.sign(place) * missingBetween(elevation);

    // Group floor nodes into indoor parts (never crossing final exit doors or
    // outdoor ground; every floor node in storeyNodes[s] belongs to exactly
    // one part so judged floor area is conserved).
    const partMap = new Map();
    const ensurePart = (c) => {
      let p = partMap.get(c);
      if (!p) {
        p = { comp: c, nodes: [], exitIds: new Set() };
        partMap.set(c, p);
      }
      return p;
    };
    const exitFloorNodes = [];
    for (const v of nodes) {
      const c = indoorComp[v];
      if (c >= 0) ensurePart(c).nodes.push(v);
      else exitFloorNodes.push(v);
    }
    for (const v of exitFloorNodes) {
      const touched = touchedIndoorParts(v, s);
      if (touched.length >= 1) ensurePart(touched[0]).nodes.push(v);
      else ensurePart(v).nodes.push(v);
    }

    // Record which indoor parts touch each raw exit id before merging at
    // MERGE_M, so doors or stairs of walled-apart parts never merge (K1).
    const partsByRawId = new Map();
    const entranceParts = [];
    for (const [v, rawId] of entrances[s]) {
      const touched = touchedIndoorParts(v, s);
      const owners = touched.length ? touched.filter((c) => partMap.has(c)) : partMap.has(v) ? [v] : [];
      entranceParts.push([rawId, owners]);
      if (owners.length) {
        let set = partsByRawId.get(rawId);
        if (!set) {
          set = new Set();
          partsByRawId.set(rawId, set);
        }
        for (const c of owners) set.add(c);
      }
    }
    rawPartsByStorey[s] = partsByRawId;

    // Canonical physical exits on storey s (door groups sharing a part merged
    // at MERGE_M and stair enclosures, each counted once).
    const { canonicalExits, rawToCanonical } = canonicalizeExits(entrances[s], partsByRawId);
    for (const [rawId, owners] of entranceParts) {
      const cid = rawToCanonical.get(rawId);
      if (!cid) continue;
      for (const c of owners) {
        const p = partMap.get(c);
        if (p) p.exitIds.add(cid);
      }
    }

    let partOrdinal = 0;
    const rawParts = [];
    for (const p of partMap.values()) {
      partOrdinal += 1;
      let pArea = 0;
      let pMaxTravel = 0;
      let pUnreached = 0;
      let cx = 0;
      let cz = 0;
      const points = [];
      for (const v of p.nodes) {
        pArea += nodeAreaWeight(graph, v) * cell;
        if (!Number.isFinite(travel[v])) pUnreached += 1;
        else pMaxTravel = Math.max(pMaxTravel, travel[v]);
        const x = graph.nodes[v * 3 + h0];
        const z = graph.nodes[v * 3 + h1];
        cx += x;
        cz += z;
        points.push([x, z]);
      }
      const k = p.nodes.length || 1;
      const labelKind = p.exitIds.size > 0 ? "part" : "pocket";
      const partName = `${labelKind} #${partOrdinal} (${pArea.toFixed(1)} m² at (${(cx / k).toFixed(1)}, ${(cz / k).toFixed(1)}))`;
      rawParts.push({
        id: p.comp,
        name: partName,
        places: p.nodes.length,
        area: pArea,
        maxTravel: pMaxTravel,
        unreached: pUnreached,
        exitIds: p.exitIds,
        points,
      });
    }

    const rawIds = new Map();
    for (const [rawId, cid] of rawToCanonical) rawIds.set(cid, [...(rawIds.get(cid) || []), rawId]);
    // The gross floor over the walkable: worked out once, and only when a pass is near a limit.
    let factor = 0;
    const gross = (grossOf[s] = () => {
      if (factor) return factor;
      const floor = [], atWalls = [];
      for (const v of nodes) (nodeAreaWeight(graph, v) > 0 ? floor : atWalls).push([graph.nodes[v * 3 + h0], graph.nodes[v * 3 + h1]]);
      return (factor = grossFactor(floor, atWalls, graph.spacing || 0.5));
    });
    const judged = judgeStoreyExits(rawParts, {
      exits: canonicalExits,
      waysOf: discharge.has(s) ? undefined : (ids) => waysAtOnce(s, ids.map((id) => rawIds.get(id) || [])),
      rank,
      sprinklered,
      limits: L,
      gross,
      needs,
    });
    if (needsAt) for (const p of judged.parts) for (const v of partMap.get(p.id).nodes) p.needs.forEach((x, j) => (needsAt[j][v] = x));
    // No exit door anywhere in the model is a gap in the model, not a count of none.
    if (!exits.length && occupants > 0) {
      judged.exitsCheck.status = "cannot tell";
      judged.exitsCheck.text = "the model shows no door out of the building, so the exits cannot be counted";
    }
    const steep = steepRamps[s] ? `a ramp of 1 in ${(1 / steepRamps[s]).toFixed(1)} leads off this storey, too steep to count as an exit (${RAMP_EGRESS.clause})` : "";
    if (steep && judged.exitsCheck.status === "fail") judged.exitsCheck.text += `; ${steep}`;

    const noWay = sound ? nodes.filter((v) => travel[v] < Infinity && sound.travel[v] === Infinity).length : 0;
    const tooFar = sound ? nodes.filter((v) => travel[v] <= limit && sound.travel[v] > limit && sound.travel[v] < Infinity).length : 0;
    const coarse = noWay
      ? `${noWay} of ${nodes.length} places get out only by a door whose link runs through a wall`
      : tooFar
        ? `${tooFar} of ${nodes.length} places get out within the limit only by a door whose link runs through a wall`
        : sound?.joined.has(s)
          ? "parts of this storey are joined only by a door whose link runs through a wall, so an exit on one side may not serve the other"
          : "";

    const checks = [
      {
        id: "travel",
        status: over ? "fail" : unreached === nodes.length ? "cannot tell" : "pass",
        text:
          unreached === nodes.length
            ? `no place on this storey reaches an exit on the graph${steep ? `: ${steep}` : ""}`
            : `longest walk to an exit ${maxTravel.toFixed(1)} m, limit ${limit.toFixed(2)} m${over ? `; ${over} of ${nodes.length} places over it` : ""}`,
        clause: L.travel.clause,
      },
      // A place with no exit on the graph is a question about the model first
      // (a door or stair it lacks, a pocket of floor), not a code failure.
      ...(unreached && unreached < nodes.length
        ? [
            {
              id: "unreached",
              status: "cannot tell",
              text: `${unreached} of ${nodes.length} places reach no exit on the graph: often a door or a stair the model lacks, or a pocket of floor; see the graph's parts`,
              clause: L.travel.clause,
            },
          ]
        : []),
      ...(lostOn.has(s)
        ? [
            {
              id: "offgraph",
              status: "cannot tell",
              text: `${Math.round(lostOn.get(s))} m² more floor at this level has no door or stair leading to it in the model, so it is not counted or judged`,
              clause: L.travel.clause,
            },
          ]
        : []),
      ...(coarse
        ? [
            {
              id: "coarse",
              status: "cannot tell",
              text: `${coarse}: the grid is too coarse to see the space behind that door, so build the graph at a finer spacing`,
              clause: L.travel.clause,
            },
          ]
        : []),
      judged.exitsCheck,
      judged.separationCheck,
    ];
    return {
      index: s,
      name: storeyNames[s] || `Storey ${ranked.indexOf(s) + 1}`,
      elevation,
      discharge: discharge.has(s),
      places: nodes.length,
      area,
      occupants,
      exits: judged.exits,
      ramps: new Set([...entrances[s].values()].filter((id) => id.startsWith("ramp "))).size,
      maxTravel,
      unreached,
      parts: judged.parts,
      groups: judged.groups,
      checks,
    };
  });

  // Exit door widths, where the IFC gives them.
  // - Compare door records against distinct exit doors on the graph (2A-i).
  // - A double door passes on one leaf's clear width (1010.1.1); without a
  //   leaf width it yields "cannot tell" (2A-ii, DW-4).
  // - Estimated clear widths cannot prove a fail or pass near the limit:
  //   frame < limit -> fail; estimated clear >= limit -> pass (estimated);
  //   frame >= limit and estimated clear < limit -> "cannot tell" with frame
  //   width shown.
  let graphExitDoors = 0;
  for (let s = 0; s < floors.length; s += 1) {
    const doorEntries = [...entrances[s]].filter(([, id]) => id.startsWith("door "));
    graphExitDoors += canonicalizeExits(doorEntries, rawPartsByStorey[s]).canonicalExits.size;
  }
  const missingRecords = Math.max(0, graphExitDoors - exitDoors.length);
  const doorLimit = L.doorWidth.value;
  // The door drawn and where it stands, for the widths the file's own numbers do not settle (doorWidths.js).
  const onGraph = new Map((graph.doors || []).filter((d) => d.itemId !== null && d.itemId !== undefined).map((d) => [d.itemId, d]));
  const placed = exitDoors.map((d) => {
    const v = onGraph.get(d?.id)?.node;
    return { operation: d?.operation, at: v >= 0 ? [graph.nodes[v * 3 + h0], graph.nodes[v * 3 + h1], graph.nodes[v * 3 + up]] : null };
  });
  const classifyExitDoor = (d, k) => {
    if (!d) return { status: "missing", clear: null, frame: null, estimated: false };
    const reading = doorReading(d, onGraph.get(d.id)?.width);
    if (reading.kind) {
      if (reading.most !== null && reading.most < doorLimit - 1e-6) return { status: "fail", clear: reading.most, frame: reading.most, estimated: true };
      if (reading.kind === "revolving" && swingBeside(placed[k], placed)) return { status: "beside", clear: reading.most, frame: reading.frame, estimated: false };
      // Wide enough even as a pair of leaves, so how it opens does not matter.
      if (reading.kind === "leaves" && reading.clear >= doorLimit - 1e-6) return { status: "pass-estimated", clear: reading.clear, frame: reading.frame, estimated: true };
      return { status: "undecided", clear: reading.clear ?? reading.most, frame: reading.frame, estimated: true, reading };
    }
    const leaves = d.leaves > 1 || pairOfLeaves(d.operation) ? Math.max(2, Number(d.leaves) || 2) : 1;
    const hasLeafProp = "leafM" in d && d.leafM !== undefined;
    if (leaves > 1 && !Number.isFinite(d.leafM)) return { status: "missing-leaf", clear: null, frame: null, estimated: false };
    if (hasLeafProp && d.leafM !== null && !Number.isFinite(d.leafM)) return { status: "missing", clear: null, frame: null, estimated: false };
    const clear = Number.isFinite(d.leafM) ? d.leafM : Number.isFinite(d.widthM) ? d.widthM : null;
    if (clear === null) return { status: "missing", clear: null, frame: null, estimated: false };
    const rawFrame = Number.isFinite(d.frameWidthM) ? d.frameWidthM : Number.isFinite(d.overallWidthM) ? d.overallWidthM * (d.leafShare > 0 ? d.leafShare : 1 / leaves) : null;
    const estimated = Boolean(d.widthEstimated);
    if (estimated) {
      if (rawFrame !== null && rawFrame < doorLimit - 1e-6) return { status: "fail", clear, frame: rawFrame, estimated: true };
      if (clear >= doorLimit - 1e-6) return { status: "pass-estimated", clear, frame: rawFrame, estimated: true };
      return { status: "cannot-tell-estimated", clear, frame: rawFrame, estimated: true };
    }
    return { status: clear < doorLimit - 1e-6 ? "fail" : "pass", clear, frame: rawFrame, estimated: false };
  };
  const doorChecks = exitDoors.map(classifyExitDoor);
  const failedDoors = doorChecks.filter((c) => c.status === "fail");
  const uncertainDoors = doorChecks.filter((c) => c.status === "cannot-tell-estimated");
  const missingLeafDoors = doorChecks.filter((c) => c.status === "missing-leaf");
  const missingOtherDoors = doorChecks.filter((c) => c.status === "missing");
  const missingDoors = doorChecks.filter((c) => c.status === "missing" || c.status === "missing-leaf");
  const estimatedPassDoors = doorChecks.filter((c) => c.status === "pass-estimated");
  const besideDoors = doorChecks.filter((c) => c.status === "beside");
  // Doors whose width says nothing by itself, by what is open about them.
  const undecided = new Map();
  for (const c of doorChecks) if (c.reading) undecided.set(c.reading.kind, [...(undecided.get(c.reading.kind) || []), c.reading]);
  const measuredCount = doorChecks.filter((c) => c.clear !== null).length;
  const totalExitDoors = Math.max(exitDoors.length, graphExitDoors);
  const totalMissing = missingDoors.length + missingRecords;
  const doorsStatus = failedDoors.length
    ? "fail"
    : !totalExitDoors || totalMissing > 0 || uncertainDoors.length > 0 || undecided.size > 0
      ? "cannot tell"
      : "pass";
  const doorsText = (() => {
    if (!exitDoors.length) return "the exit doors' widths are not in the file";
    if (!measuredCount && !undecided.size) {
      if (missingLeafDoors.length) {
        const partsText = [
          `${missingLeafDoors.length} double exit door${missingLeafDoors.length === 1 ? "" : "s"} without a single-leaf clear width (cannot tell)`,
        ];
        if (missingOtherDoors.length) partsText.push(`${missingOtherDoors.length} without a width (cannot tell)`);
        if (missingRecords) partsText.push(`${missingRecords} exit${missingRecords === 1 ? "" : "s"} on the graph without a door width record (cannot tell)`);
        return partsText.join("; ");
      }
      return "the exit doors' widths are not in the file";
    }
    const partsText = [];
    const estNote = estimatedPassDoors.length || uncertainDoors.length || failedDoors.some((c) => c.estimated) ? " (estimated from frame width)" : "";
    if (failedDoors.length) {
      partsText.push(`${failedDoors.length} narrower than ${doorLimit} m`);
    } else if (!uncertainDoors.length && !totalMissing && !undecided.size) {
      partsText.push(`all at least ${doorLimit} m${estimatedPassDoors.length ? " (estimated)" : ""}`);
    }
    if (uncertainDoors.length) {
      const frames = [...new Set(uncertainDoors.map((c) => (c.frame !== null ? `${c.frame.toFixed(3)} m` : `${c.clear.toFixed(3)} m est.`)))];
      partsText.push(`${uncertainDoors.length} cannot tell (frame ${frames.slice(0, 3).join(", ")}; estimated clear below ${doorLimit} m)`);
    }
    for (const [kind, readings] of undecided) partsText.push(undecidedText(kind, readings));
    if (besideDoors.length) partsText.push(`${besideDoors.length} revolving door${besideDoors.length === 1 ? " has" : "s have"} a swinging exit door beside ${besideDoors.length === 1 ? "it" : "them"}`);
    if (missingLeafDoors.length) {
      partsText.push(`${missingLeafDoors.length} double exit door${missingLeafDoors.length === 1 ? "" : "s"} without a single-leaf clear width (cannot tell)`);
    }
    if (missingOtherDoors.length) partsText.push(`${missingOtherDoors.length} without a clear width (cannot tell)`);
    if (missingRecords) partsText.push(`${missingRecords} exit${missingRecords === 1 ? "" : "s"} on the graph without a door width record (cannot tell)`);
    return `${measuredCount} of ${totalExitDoors} exit doors with a width${estNote}; ${partsText.join("; ")}`;
  })();
  const doors = {
    status: doorsStatus,
    text: doorsText,
    clause: [L.doorWidth.clause, ...Object.keys(DOOR_CLAUSES).filter((kind) => undecided.has(kind) || (kind === "revolving" && besideDoors.length)).map((kind) => DOOR_CLAUSES[kind])].join("; "),
  };

  // High-rise: the highest occupied storey above the level of exit discharge.
  const occupied = storeys.map((s) => s.elevation);
  const base = groundLevel;
  const height = occupied.length ? Math.max(...occupied) - base : 0;
  const highRise = height > L.highRise.value;
  // A floor above it that is not on the graph may be occupied too.
  const topMissing = missing.length ? Math.max(...missing.map((m) => m.height)) - base : 0;
  const higher = topMissing > height + 0.6;
  const highRiseOpen = !highRise && topMissing > L.highRise.value;
  const building = {
    height,
    highRise,
    // Only a floor the graph lacks is above the limit: it cannot tell.
    highRiseOpen,
    text:
      `the highest occupied floor is ${height.toFixed(1)} m above the level of exit discharge` +
      (higher ? `, and the model has a floor at ${topMissing.toFixed(1)} m that is not on the graph` : "") +
      `: ${highRise ? "a high-rise building" : highRiseOpen ? "it may be a high-rise building" : "not a high-rise building"}`,
    clause: L.highRise.clause,
    provisions: highRise ? L.highRiseProvisions.filter((p) => height > p.above).map((p) => p.text) : [],
    sprinklered,
    sprinklers: sprinklerCheck({
      storeys: storeys.map((s) => ({
        above: s.elevation - base,
        area: s.area,
        occupants: s.occupants,
        occupantsGross: s.elevation - base > 0 && s.occupants >= 0.8 * TALL.occupants && s.occupants < TALL.occupants ? Math.ceil((s.area * grossOf[s.index]()) / L.occupantArea.value) : s.occupants,
      })),
      missing: missing.map((m) => ({ above: m.height - base })),
      limit: L.highRise.value,
      sprinklered,
    }),
  };

  return {
    limits: L,
    building,
    storeys,
    // Levels with floor in the model and none on the graph, highest first: nothing there was judged.
    missing: missing.map((m) => ({
      elevation: m.height,
      above: m.height - base,
      area: m.area,
      status: "cannot tell",
      text: `${Math.round(m.area)} m² of floor ${Math.abs(m.height - base).toFixed(1)} m ${m.height < base ? "below" : "above"} the level of exit discharge has no door or stair leading to it in the model, so this level is not judged`,
    })),
    doors,
    travel,
    limit,
    ...(needsAt ? { needs: needsAt } : {}),
    open: { unsureArea: [...unsureArea], looseCount: looseCount.map((x) => x.size) } };
}
