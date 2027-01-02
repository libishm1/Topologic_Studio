/**
 * The egress map on the walkable graph
 * (wiki/roadmap/evacuation-map-and-accessibility-audit-plan-2026-11-11.md):
 * the walk to the nearest exit from everywhere, as the code check's
 * (codeCheck.js exitEntrances: exit doors on the storeys that have them,
 * stair entrances elsewhere), read room by room and exit by exit.
 *
 * - The walk from each room's worst place, and its route (one multi-source
 *   Dijkstra from all exits: Dijkstra 1959; Ahuja, Magnanti and Orlin 1993).
 * - Each exit's catchment: the floor it is nearest for.
 * - Contours of the walk every few metres.
 * - The blocked-exit sweep: each exit closed in turn and the floor solved
 *   again; then the worst-first cascade, the exit whose loss lengthens the
 *   farthest walk most closed next, round after round. Removing the most
 *   damaging element first is the targeted attack of network robustness
 *   (Albert, Jeong and Barabasi 2000); as a building manager's test of a
 *   floor's exits, "redundant alone, critical together", it is Poux's (2026).
 * - The common path (the walk before a second, separate way out opens: the
 *   Gromov product of the walks to two exits, for the best pair), with dead-end
 *   corridors told from rooms by their IfcSpace names, against IBC 2021
 *   1020.5 for corridors and Table 1006.2.1 for rooms.
 * - Doors no way out can do without: each door shut in turn, on the graph of
 *   pieces of floor and stairs joined by doors (shutDoors.js); such doors are
 *   that graph's articulation points (Tarjan 1974).
 * - Values within NEAR_LIMIT of a limit listed for measuring on site (after
 *   Poux 2026: a tape check, not a pass).
 */
import { exitEntrances, nodeAreaWeight } from "./codeCheck.js";
import { edgeLengths } from "./route.js";
import { buildingParts, closeExits, partsWithWayOut } from "./shutDoors.js";
import { floorHeightAt } from "./spaceFloors.js";

const KIND_STAIR = 1;
const KIND_DOOR = 2;
/** Exit doors closer than this (m) on one storey are one exit: double doors. */
const MERGE_M = 2;

/** A value this close below its limit (a share of it) is listed for measuring on site. */
export const NEAR_LIMIT = 0.05;
/** IBC 2021 1020.5, Group B: dead-end corridors 20 ft, 50 ft sprinklered (from summaries; to check against the text). */
export const DEAD_END_LIMIT = { plain: 6.096, sprinklered: 15.24 };
/** IBC 2021 1020.5's exception: no limit where the dead end is shorter than this many times its least width. */
export const DEAD_END_WIDTHS = 2.5;
/** IBC 2021 Table 1006.2.1, Group B common path: 100 ft sprinklered, or with 30 occupants or fewer; else 75 ft (secondary sources; to check). */
export const COMMON_PATH_LIMIT = { sprinklered: 30.48, few: 30.48, many: 22.86, fewOccupants: 30 };
/** One-way floor: a common path longer than this (m); shorter is a lattice's corner, not a dead end. */
export const ONE_WAY_M = 1;
/** A dead-end corridor shorter than this (m) is not listed (Poux 2026 lists those over 2 m). */
export const MIN_DEAD_END_M = 2;
/** A room is cut off when this share of its floor that had a way out has none. */
const CUT_OFF = 0.8;
/** A piece of floor in no room smaller than this (m²) is a strip of slab at a doorway, not floor people are cut off on. */
const SLIVER_M2 = 1;
/** Floor in no room is reported behind a door from this much (m²): less is a threshold or a gap between spaces. */
const FLOOR_ONLY_M2 = 5;
/**
 * Spaces whose names say they are circulation: their one-way floor is a dead-end corridor, not a room's common path.
 * By whole words in any alphabet, and by the end of a compound (Fluchtflur, Laubengang); the Arabic words are
 * corridor, lobby, foyer and gallery, with or without the article.
 */
export const CIRCULATION_NAME = /(?<!\p{L})(?:corridor|corr|hallway|circulation|passage|passageway|lobby|foyer|vestibule|gallery|concourse|walkway|landing|egress|flur|korr?idor|gang|couloir|pasillo|corridoio|corredor|(?:ال)?(?:ممر|ممرات|رده[ةه]|بهو|رواق))(?!\p{L})|\p{L}(?:flur|(?<!waren(?:ein|aus))gang|korridor|corridor|hallway)(?!\p{L})/iu;

/** A binary min-heap of (key, value) pairs in typed arrays, growing as needed. */
class MinHeap {
  constructor(capacity = 1024) {
    this.keys = new Float64Array(capacity);
    this.vals = new Int32Array(capacity);
    this.size = 0;
  }
  push(key, val) {
    if (this.size === this.keys.length) {
      const keys = new Float64Array(this.size * 2);
      keys.set(this.keys);
      const vals = new Int32Array(this.size * 2);
      vals.set(this.vals);
      this.keys = keys;
      this.vals = vals;
    }
    let i = this.size++;
    const K = this.keys, V = this.vals;
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (K[p] <= key) break;
      K[i] = K[p];
      V[i] = V[p];
      i = p;
    }
    K[i] = key;
    V[i] = val;
  }
  /** The smallest key's value; its key is left in `top`. */
  pop() {
    const K = this.keys, V = this.vals;
    const val = V[0];
    this.top = K[0];
    const n = --this.size;
    if (n > 0) {
      const key = K[n], v = V[n];
      let i = 0;
      for (;;) {
        const l = 2 * i + 1;
        if (l >= n) break;
        const r = l + 1;
        const m = r < n && K[r] < K[l] ? r : l;
        if (K[m] >= key) break;
        K[i] = K[m];
        V[i] = V[m];
        i = m;
      }
      K[i] = key;
      V[i] = v;
    }
    return val;
  }
}
export { MinHeap };

/** The node's plan coordinates (the axes other than up). */
const planOf = (graph) => {
  const up = { x: 0, y: 1, z: 2 }[graph.upAxis || "y"] ?? 1;
  const [h0, h1] = [0, 1, 2].filter((c) => c !== up);
  return { up, h0, h1 };
};

/**
 * Each node's room: the smallest room (roomsFromSpaces, sprinklers.js) whose
 * footprint holds the node in plan with its floor within 0.6 m of the node's;
 * -1 for none.
 */
export function roomsOfNodes(graph, rooms) {
  const n = graph.nodes.length / 3;
  const out = new Int32Array(n).fill(-1);
  if (!rooms?.length) return out;
  const { up, h0, h1 } = planOf(graph);
  const lift = graph.agentHeight || 0;
  const P = graph.nodes;
  const CELL = 2;
  const grid = new Map();
  const boxes = rooms.map((r, i) => {
    if (!r?.footprint) return null;
    const T = r.footprint;
    let a0 = Infinity, a1 = -Infinity, b0 = Infinity, b1 = -Infinity;
    for (let k = 0; k < T.length; k += 2) {
      a0 = Math.min(a0, T[k]);
      a1 = Math.max(a1, T[k]);
      b0 = Math.min(b0, T[k + 1]);
      b1 = Math.max(b1, T[k + 1]);
    }
    for (let a = Math.floor(a0 / CELL); a <= Math.floor(a1 / CELL); a += 1) {
      for (let b = Math.floor(b0 / CELL); b <= Math.floor(b1 / CELL); b += 1) {
        const key = `${a},${b}`;
        if (!grid.has(key)) grid.set(key, []);
        grid.get(key).push(i);
      }
    }
    return { a0, a1, b0, b1 };
  });
  const inside = (T, x, y) => {
    for (let k = 0; k < T.length; k += 6) {
      const d1 = (x - T[k + 2]) * (T[k + 1] - T[k + 3]) - (T[k] - T[k + 2]) * (y - T[k + 3]);
      const d2 = (x - T[k + 4]) * (T[k + 3] - T[k + 5]) - (T[k + 2] - T[k + 4]) * (y - T[k + 5]);
      const d3 = (x - T[k]) * (T[k + 5] - T[k + 1]) - (T[k + 4] - T[k]) * (y - T[k + 1]);
      const neg = d1 < -1e-9 || d2 < -1e-9 || d3 < -1e-9;
      const pos = d1 > 1e-9 || d2 > 1e-9 || d3 > 1e-9;
      if (!(neg && pos)) return true;
    }
    return false;
  };
  for (let v = 0; v < n; v += 1) {
    const x = P[v * 3 + h0], y = P[v * 3 + h1], h = P[v * 3 + up] - lift;
    const list = grid.get(`${Math.floor(x / CELL)},${Math.floor(y / CELL)}`);
    if (!list) continue;
    let best = -1;
    for (const i of list) {
      const r = rooms[i], b = boxes[i];
      if (x < b.a0 || x > b.a1 || y < b.b0 || y > b.b1) continue;
      // On a floor with a stage or a ramp: its height at that place (sprinklers.js floorHeights).
      if (Math.abs(h - (r.floorHeights ? floorHeightAt(r.footprint, r.floorHeights, x, y) ?? Infinity : r.floor)) > 0.6) continue;
      if ((best < 0 || r.area < rooms[best].area) && inside(r.footprint, x, y)) best = i;
    }
    out[v] = best;
  }
  return out;
}

/** A name that says what a room is (a word of three letters or more, in any alphabet), as against a code such as "A101". */
const SAYS_WHAT = /\p{L}{3,}/u;
/** Long and narrow, but never a corridor: a balcony, a shaft, a store, a row of toilets. */
const NOT_CIRCULATION = /toilet|restroom|washroom|washing(?!ton)|shower|bath|dusche|waschr|(?<!\p{L})wcs?(?!\p{L})|bad(?!\p{L})|badezimmer|büro|office|storage|(?<!\p{L})store(?!y)|lager|abstell|closet|trash|refuse|müll|balkon|balcony|loggia|terra(?:ce|sse)|schacht|shaft/iu;
/** Words beside those that leave it open ("Office hall", "WC entry"): then the shape decides, as for any other name. */
const PERHAPS = /(?<!\p{L})(?:hall|entry|entrance|vest|aisle|access)(?!\p{L})|vorraum|diele/iu;
/** A name without its codes, its letters whole: "00_Corridor" is a corridor. */
const words = (name) => (name || "").normalize("NFC").replace(/[_\d]+/g, " ");

/**
 * What makes a room circulation: its "name"; or, unless its name says it is
 * something else, its "shape", long and narrow (at least 3 to 1, at most 3 m
 * wide); or, where its name says nothing, Poux's (2026) "rule": the storey's
 * largest space, one an exit opens from, or one with four doors or more
 * (`facts`: {doors, exit, largest}). Null for a room.
 */
export function circulationBy(room, facts = null) {
  if (!room) return null;
  const name = words(room.name);
  if (CIRCULATION_NAME.test(name)) return "name";
  if (NOT_CIRCULATION.test(name) && !PERHAPS.test(name)) return null;
  const half = room.rect?.half;
  if (half && half[1] > 0 && half[0] / half[1] >= 3 && 2 * half[1] <= 3) return "shape";
  if (SAYS_WHAT.test(name)) return null;
  return facts && (facts.largest || facts.exit || facts.doors >= 4) ? "rule" : null;
}
export const isCirculation = (room, facts = null) => circulationBy(room, facts) !== null;

/**
 * The exits, grouped: exit doors within MERGE_M on one storey are one exit,
 * each stair one. Also the base every solve shares.
 */
export function prepareEgress(graph, { exits = [], levels = [], useWalls = true, streetElevation = null, rooms = null, doorNames = null } = {}) {
  const n = graph.nodes.length / 3;
  const kinds = graph.kinds || new Uint8Array(n);
  const base = exitEntrances(graph, { exits, levels, useWalls, streetElevation });
  const { up, h0, h1 } = planOf(graph);
  const P = graph.nodes;
  const lengths = edgeLengths(graph);
  const groups = [];
  const stairGroup = new Map();
  const groupOf = base.floors.map(() => new Map()); // per storey: node -> group
  const stairOf = (piece) => {
    if (!stairGroup.has(piece)) {
      stairGroup.set(piece, groups.length);
      groups.push({ kind: "stair", piece, nodes: [], storeys: new Set(), label: `Stair ${stairGroup.size}` });
    }
    return stairGroup.get(piece);
  };
  // Register only stair pieces that actually serve as exits (on an upper
  // storey entrance or escaping a discharge-storey pocket), including the
  // pocket's own stair entrance nodes on the discharge storey so commonPaths
  // measures between-exit distance on that storey (P4-01 / 7B).
  for (let v = 0; v < n; v += 1) {
    if (!base.dischargePocket[v]) continue;
    const s = base.storeyOf[v];
    if (s < 0) continue;
    for (let k = base.indptr[v]; k < base.indptr[v + 1]; k += 1) {
      const w = base.neighbours[k];
      if (base.stairPiece[w] >= 0 && base.stairReachesExit[w] && !(base.blocked && base.blocked[base.edgeIds[k]])) {
        const g = stairOf(base.stairPiece[w]);
        if (!groupOf[s].has(v)) {
          groups[g].nodes.push(v);
          groups[g].storeys.add(s);
          groupOf[s].set(v, g);
        }
      }
    }
  }
  let doors = 0;
  base.entrances.forEach((map, s) => {
    for (const [v, id] of map) {
      let g;
      if (id.startsWith("stair ")) g = stairOf(Number(id.slice(6)));
      else {
        const x = P[v * 3 + h0], y = P[v * 3 + h1];
        // A ramp is one exit, however wide its head.
        const ramp = id.startsWith("ramp ") ? id : null;
        g = groups.findIndex((q) => q.kind === "door" && q.storeys.has(s) && ((ramp && q.ramp === ramp) || Math.hypot(q.x - x, q.y - y) < MERGE_M));
        if (g < 0) {
          doors += 1;
          g = groups.length;
          groups.push({ kind: "door", nodes: [], storeys: new Set([s]), x, y, label: null, ...(ramp ? { ramp } : {}) });
        }
      }
      groups[g].nodes.push(v);
      groups[g].storeys.add(s);
      groupOf[s].set(v, g);
    }
  });
  // Door exits by name where the model gives one, else numbered.
  let k = 0;
  for (const g of groups) {
    if (g.kind !== "door") continue;
    k += 1;
    const named = g.nodes.map((v) => doorNames?.get?.(v)).find(Boolean);
    g.label = named ? `Exit ${k} (${named})` : `Exit ${k}`;
    const at = g.nodes[0];
    g.position = [P[at * 3], P[at * 3 + 1], P[at * 3 + 2]];
  }
  for (const g of groups) if (g.kind === "stair" && !g.position && g.nodes.length) g.position = [P[g.nodes[0] * 3], P[g.nodes[0] * 3 + 1], P[g.nodes[0] * 3 + 2]];
  const roomOf = rooms ? roomsOfNodes(graph, rooms) : new Int32Array(n).fill(-1);
  // Each room's doors, whether an exit opens from it, and each storey's largest room.
  const R = (rooms || []).length;
  const doorCount = new Int32Array(R), exitRoom = new Uint8Array(R), storeyOfRoom = new Int32Array(R).fill(-1);
  for (let v = 0; v < n; v += 1) {
    if (roomOf[v] >= 0 && base.storeyOf[v] >= 0) storeyOfRoom[roomOf[v]] = base.storeyOf[v];
    if (kinds[v] !== KIND_DOOR) continue;
    const sides = new Set();
    for (let k = base.indptr[v]; k < base.indptr[v + 1]; k += 1) if (roomOf[base.neighbours[k]] >= 0) sides.add(roomOf[base.neighbours[k]]);
    for (const r of sides) doorCount[r] += 1;
  }
  for (const g of groups) if (g.kind === "door") for (const v of g.nodes) {
    if (roomOf[v] >= 0) exitRoom[roomOf[v]] = 1;
    for (let k = base.indptr[v]; k < base.indptr[v + 1]; k += 1) if (roomOf[base.neighbours[k]] >= 0) exitRoom[roomOf[base.neighbours[k]]] = 1;
  }
  const largest = new Map();
  for (let r = 0; r < R; r += 1) {
    const s = storeyOfRoom[r];
    if (s >= 0 && (!largest.has(s) || rooms[r].area > rooms[largest.get(s)].area)) largest.set(s, r);
  }
  const circulation = Uint8Array.from((rooms || []).map((room, r) => (isCirculation(room, { doors: doorCount[r], exit: exitRoom[r], largest: largest.get(storeyOfRoom[r]) === r }) ? 1 : 0)));
  return { ...base, graph, exits, n, kinds, lengths, groups, groupOf, stairGroup, roomOf, rooms: rooms || [], circulation, doorCount, doors, up, h0, h1 };
}

/**
 * The walk to the nearest open exit from every node, on its own storey, with
 * the exit it reaches and the node before it on that walk. `closed`: exit
 * groups not walked to, though their doors can still be walked through
 * (shutDoors.js closeExits shuts them). A part of a storey with exit doors that
 * reaches none of them leaves by a stair (an exit stair is an exit, IBC 202),
 * as the code check.
 */
export function exitField(base, closed = null) {
  const { n, storeyOf, interiorStep, entrances, discharge, dischargePocket, indptr, neighbours, edgeIds, blocked, lengths, groupOf, stairGroup, stairPiece, stairReachesExit } = base;
  const dist = new Float64Array(n).fill(Infinity);
  const exit = new Int32Array(n).fill(-1);
  const parent = new Int32Array(n).fill(-1);
  const heap = new MinHeap(1024);
  const walkStoreyOf = (v) => (storeyOf[v] >= 0 ? storeyOf[v] : interiorStep ? interiorStep[v] : -1);
  const seed = (v, g) => {
    if (closed?.has(g) || dist[v] === 0) return;
    dist[v] = 0;
    exit[v] = g;
    heap.push(0, v);
  };
  const spread = () => {
    while (heap.size) {
      const v = heap.pop();
      const d = heap.top;
      if (d > dist[v]) continue;
      const sv = walkStoreyOf(v);
      for (let k = indptr[v]; k < indptr[v + 1]; k += 1) {
        const w = neighbours[k];
        if (walkStoreyOf(w) !== sv || (blocked && blocked[edgeIds[k]])) continue;
        const nd = d + lengths[edgeIds[k]];
        if (nd < dist[w]) {
          dist[w] = nd;
          exit[w] = exit[v];
          parent[w] = v;
          heap.push(nd, w);
        }
      }
    }
  };
  entrances.forEach((map, s) => {
    for (const v of map.keys()) seed(v, groupOf[s].get(v));
  });
  spread();
  for (const s of discharge) {
    for (let v = 0; v < n; v += 1) {
      if (!dischargePocket[v] || storeyOf[v] !== s || Number.isFinite(dist[v])) continue;
      for (let k = indptr[v]; k < indptr[v + 1]; k += 1) {
        const w = neighbours[k];
        if (stairPiece[w] >= 0 && stairReachesExit[w] && !(blocked && blocked[edgeIds[k]])) {
          seed(v, stairGroup.get(stairPiece[w]));
        }
      }
    }
  }
  spread();
  return { dist, exit, parent };
}

/** The floor nodes the readings count: on a storey, floor cells only, and not outdoors, as the code check. */
const floorNodes = (base) => {
  const out = [];
  for (let v = 0; v < base.n; v += 1) if (base.storeyOf[v] >= 0 && base.kinds[v] === 0 && !base.outdoor[v]) out.push(v);
  return out;
};

/** Farthest and mean walk, the share over the limit and the floor reaching no exit, but for places `leftOut`. */
function summary(base, field, nodes, limit, cell, leftOut = null) {
  let far = 0, sum = 0, count = 0, over = 0, unreachedArea = 0, at = -1;
  for (const v of nodes) {
    const d = field.dist[v];
    if (!Number.isFinite(d)) {
      if (!leftOut?.(v)) unreachedArea += nodeAreaWeight(base.graph, v) * cell;
      continue;
    }
    if (d > far) {
      far = d;
      at = v;
    }
    sum += d;
    count += 1;
    if (d > limit) over += 1;
  }
  return { farthest: far, farthestNode: at, mean: count ? sum / count : 0, overShare: count ? over / count : 0, unreachedArea, nobody: count === 0 };
}

/** Each room's worst place, its walk, exit and route (node list, from the place to the exit). */
function roomWorst(base, field) {
  const { roomOf, rooms } = base;
  const worst = new Map();
  for (let v = 0; v < base.n; v += 1) {
    const r = roomOf[v];
    // Leave stair, escalator, landing (storeyOf < 0) and door nodes out of a room's worst distance (6B).
    if (r < 0 || base.storeyOf[v] < 0 || base.kinds[v] === KIND_DOOR || base.outdoor[v]) continue;
    const d = field.dist[v];
    let w = worst.get(r);
    if (!w) {
      w = { node: -1, dist: -Infinity, unreached: 0, unreachedNode: -1, nodes: 0 };
      worst.set(r, w);
    }
    w.nodes += 1;
    // Unreached (non-finite) places must never be overwritten by a shorter
    // finite distance elsewhere in the same room (P3-01).
    if (!Number.isFinite(d)) {
      w.unreached += 1;
      if (w.unreachedNode < 0) w.unreachedNode = v;
    } else if (d > w.dist) {
      w.dist = d;
      w.node = v;
    }
  }
  return [...worst].map(([r, w]) => {
    const hasUnreached = w.unreached > 0;
    const maxReachedDist = w.node >= 0 ? w.dist : null;
    const node = hasUnreached ? w.unreachedNode : w.node;
    const dist = hasUnreached ? Infinity : w.dist;
    const reachedExit = w.node >= 0 ? field.exit[w.node] : -1;
    return {
      room: r,
      name: rooms[r]?.name || null,
      node,
      dist,
      exit: hasUnreached ? -1 : reachedExit,
      reachedNode: w.node,
      reachedExit,
      nodes: w.nodes,
      unreached: w.unreached,
      maxReachedDist,
    };
  });
}

/** The route from a node down its field to the exit: node indices. */
export function routeOf(field, v) {
  const out = [];
  for (let guard = 0; v >= 0 && guard < 1e6; guard += 1) {
    out.push(v);
    v = field.parent[v];
  }
  return out;
}

/**
 * Contour dashes where the walk crosses each multiple of `step` (m): a short
 * segment across each link that crosses, in the viewer frame.
 */
export function contours(base, dist, { step = 5 } = {}) {
  const { graph, h0, h1 } = base;
  const P = graph.nodes;
  const E = graph.edges;
  const half = (graph.spacing || 0.5) * 0.45;
  const out = [];
  for (let e = 0; e < E.length / 2; e += 1) {
    // The two sides of a wall are far apart to walk: a link through it would draw a dash along the wall.
    if (base.blocked && base.blocked[e]) continue;
    const a = E[e * 2], b = E[e * 2 + 1];
    const da = dist[a], db = dist[b];
    if (!Number.isFinite(da) || !Number.isFinite(db) || Math.floor(da / step) === Math.floor(db / step)) continue;
    if (base.storeyOf[a] < 0 || base.storeyOf[a] !== base.storeyOf[b]) continue;
    const level = Math.max(Math.floor(da / step), Math.floor(db / step)) * step;
    const t = (level - da) / (db - da);
    const p = [0, 1, 2].map((c) => P[a * 3 + c] + t * (P[b * 3 + c] - P[a * 3 + c]));
    const ux = P[b * 3 + h0] - P[a * 3 + h0], uy = P[b * 3 + h1] - P[a * 3 + h1];
    const len = Math.hypot(ux, uy) || 1;
    const q0 = p.slice(), q1 = p.slice();
    q0[h0] -= (-uy / len) * half;
    q0[h1] -= (ux / len) * half;
    q1[h0] += (-uy / len) * half;
    q1[h1] += (ux / len) * half;
    out.push(...q0, ...q1);
  }
  return Float32Array.from(out);
}

/**
 * Each exit closed in turn, then the worst-first cascade: the exit whose loss
 * lengthens the farthest walk most (floor reaching no exit first) closed
 * next, for at most `rounds` rounds or until one exit is left. A closed exit
 * is shut: nobody walks through it, and a stair that leads only to it is no
 * way out either (shutDoors.js closeExits).
 */
export function exitSweep(base, { limit = Infinity, rounds = 6, onProgress = null } = {}) {
  const nodes = floorNodes(base);
  const cell = (base.graph.spacing || 0.5) ** 2;
  const all = exitField(base);
  const baseRooms = roomWorst(base, all);
  // Not counted as cut off by a closed exit: its own doorway, and slivers of slab at it.
  const { partOf, count, adj } = buildingParts(base);
  const size = new Float64Array(count), inRoom = new Uint8Array(count);
  for (const v of nodes) {
    if (partOf[v] < 0) continue;
    size[partOf[v]] += nodeAreaWeight(base.graph, v) * cell;
    if (base.roomOf[v] >= 0) inRoom[partOf[v]] = 1;
  }
  const sliver = (v, shut) => !inRoom[partOf[v]] && size[partOf[v]] < SLIVER_M2 && adj[partOf[v]]?.some((p) => shut[p]);
  const open = base.groups.map((_, g) => g).filter((g) => base.groups[g].nodes.length);
  const solves = { done: 0, total: open.length + Math.max(0, Math.min(rounds, open.length - 1)) * open.length };
  const score = (s) => [s.unreachedArea, s.farthest, s.mean];
  const worse = (a, b) => {
    const x = score(a), y = score(b);
    for (let i = 0; i < 3; i += 1) if (Math.abs(x[i] - y[i]) > 1e-9) return x[i] > y[i];
    return false;
  };
  const solve = (closed) => {
    const { shut, view } = closeExits(base, closed);
    const field = exitField(view);
    solves.done += 1;
    onProgress?.(solves.done, solves.total);
    const leftOut = (v) => shut[partOf[v]] || (Number.isFinite(all.dist[v]) && sliver(v, shut));
    return { field, ...summary(base, field, nodes, limit, cell, leftOut) };
  };
  // Rooms that leave by another exit, and rooms that now have none, by each room's worst place that had one.
  const moved = (field) => {
    let roomsRerouted = 0, roomsCutOff = 0;
    for (const r of baseRooms) {
      if (r.reachedNode < 0) continue;
      const now = field.exit[r.reachedNode];
      if (now < 0) roomsCutOff += 1;
      else if (now !== r.reachedExit) roomsRerouted += 1;
    }
    return { roomsRerouted, roomsCutOff };
  };
  const single = open.map((g) => {
    const s = solve(new Set([g]));
    return { exit: g, label: base.groups[g].label, farthest: s.farthest, mean: s.mean, overShare: s.overShare, unreachedArea: s.unreachedArea, nobody: s.nobody, ...moved(s.field) };
  });
  const cascade = [];
  const closed = new Set();
  for (let r = 0; r < rounds && closed.size < open.length - 1; r += 1) {
    let pick = null;
    for (const g of open) {
      if (closed.has(g)) continue;
      const s = solve(new Set([...closed, g]));
      if (!pick || worse(s, pick)) pick = { ...s, exit: g };
    }
    if (!pick) break;
    closed.add(pick.exit);
    cascade.push({ exit: pick.exit, label: base.groups[pick.exit].label, closed: [...closed], farthest: pick.farthest, mean: pick.mean, overShare: pick.overShare, unreachedArea: pick.unreachedArea, nobody: pick.nobody });
    if (pick.unreachedArea > 0 && pick.farthest === 0) break;
  }
  return { single, cascade, rounds: Math.min(rounds, Math.max(0, open.length - 1)), exits: open.length };
}

/**
 * The walk before a second, separate way out opens, at every node: with dA
 * and dB the walks to two exits and dAB the walk between them,
 * (dA + dB - dAB) / 2 (the Gromov product), the least over every pair of exits
 * the node reaches: the code asks for a way to any two, and the two nearest may
 * both be at one end of a corridor. A node that reaches one exit only is all
 * common path. One field per exit; null past `maxExits`.
 */
export function commonPaths(base, { maxExits = 40 } = {}) {
  const live = base.groups.map((_, g) => g).filter((g) => base.groups[g].nodes.length);
  if (!live.length || live.length > maxExits) return null;
  const fields = live.map((g) => exitField(base, new Set(live.filter((h) => h !== g))).dist);
  const m = live.length;
  const S = base.floors.length;
  const storeyOf = base.storeyOf;
  // Precompute inter-exit distances per storey so a node never borrows a
  // shorter distance between two stairs from another floor (P3-02).
  const betweenByStorey = new Float64Array(S * m * m).fill(Infinity);
  const betweenAny = new Float64Array(m * m).fill(Infinity);
  for (let a = 0; a < m; a += 1) {
    const fa = fields[a];
    for (let b = 0; b < m; b += 1) {
      if (a === b) continue;
      const idxAny = a * m + b;
      for (const u of base.groups[live[b]].nodes) {
        const du = fa[u];
        if (!Number.isFinite(du)) continue;
        if (du < betweenAny[idxAny]) betweenAny[idxAny] = du;
        const su = storeyOf[u];
        if (su >= 0 && su < S) {
          const idxS = (su * m + a) * m + b;
          if (du < betweenByStorey[idxS]) betweenByStorey[idxS] = du;
        }
      }
    }
  }
  const n = base.n;
  const out = new Float64Array(n).fill(Infinity);
  const reached = new Int32Array(m);
  for (let v = 0; v < n; v += 1) {
    let k = 0, least = Infinity;
    for (let i = 0; i < m; i += 1) {
      if (!Number.isFinite(fields[i][v])) continue;
      reached[k++] = i;
      least = Math.min(least, fields[i][v]);
    }
    if (!k) continue;
    const sv = storeyOf[v];
    const between = sv >= 0 && sv < S ? betweenByStorey : betweenAny, at = sv >= 0 && sv < S ? sv * m : 0;
    for (let x = 0; x < k; x += 1) for (let y = x + 1; y < k; y += 1) {
      const a = reached[x], b = reached[y];
      const apart = between[(at + a) * m + b];
      if (Number.isFinite(apart)) least = Math.min(least, Math.max(0, (fields[a][v] + fields[b][v] - apart) / 2));
    }
    out[v] = least;
  }
  return out;
}

/**
 * Dead-end corridors and rooms' common paths. One-way floor (a common path
 * over ONE_WAY_M) in circulation spaces, as connected pieces: each a dead-end
 * corridor, its length the longest common path in it (the walk back to where
 * two ways open), its tip there, its mouth where it is shortest, and its
 * least width (`widthAt`, m a node). Rooms take their longest common path,
 * against Table 1006.2.1 by their occupant load. `judged`: whether any floor
 * lies in a room, so that a corridor or a room could be told at all; `bare`:
 * the longest one-way walk on covered floor in no room, FLOOR_ONLY_M2 of it or
 * more, against both limits.
 */
export function deadEnds(base, common, { sprinklered = false, widthAt = null, occupantArea = 9 } = {}) {
  const { n, roomOf, rooms, indptr, neighbours, edgeIds, blocked, storeyOf, kinds, graph, lengths, outdoor } = base;
  const P = graph.nodes;
  const circulation = base.circulation || Uint8Array.from(rooms.map((r) => (isCirculation(r) ? 1 : 0)));
  const limit = sprinklered ? DEAD_END_LIMIT.sprinklered : DEAD_END_LIMIT.plain;
  // One-way floor by the Gromov product; its depth by a search back to the
  // two-way floor, since a difference of distances reads short round corners
  // (Poux 2026: a 5.0 m stub read 4.6 m). The search starts from each two-way
  // node at its own common path, so it carries on from where two ways open,
  // not from the edge of the threshold.
  const oneWay = new Uint8Array(n);
  const depth = new Float64Array(n).fill(Infinity);
  const heap = new MinHeap(1024);
  for (let v = 0; v < n; v += 1) {
    if (!Number.isFinite(common[v])) continue;
    if (common[v] > ONE_WAY_M) oneWay[v] = 1;
    else {
      depth[v] = common[v];
      heap.push(common[v], v);
    }
  }
  while (heap.size) {
    const v = heap.pop();
    const d = heap.top;
    if (d > depth[v]) continue;
    for (let k = indptr[v]; k < indptr[v + 1]; k += 1) {
      const w = neighbours[k];
      if (!oneWay[w] || storeyOf[w] !== storeyOf[v] || (blocked && blocked[edgeIds[k]])) continue;
      const nd = d + lengths[edgeIds[k]];
      if (nd < depth[w]) {
        depth[w] = nd;
        heap.push(nd, w);
      }
    }
  }
  // A one-way piece that never meets two-way floor (a storey with one exit) keeps its Gromov value: all of it is common path.
  for (let v = 0; v < n; v += 1) if (oneWay[v] && !Number.isFinite(depth[v])) depth[v] = common[v];
  const seen = new Uint8Array(n);
  const corridors = [];
  for (let v = 0; v < n; v += 1) {
    if (seen[v] || !oneWay[v] || outdoor[v] || roomOf[v] < 0 || !circulation[roomOf[v]]) continue;
    const piece = [];
    const stack = [v];
    seen[v] = 1;
    while (stack.length) {
      const u = stack.pop();
      piece.push(u);
      for (let k = indptr[u]; k < indptr[u + 1]; k += 1) {
        const w = neighbours[k];
        if (seen[w] || storeyOf[w] !== storeyOf[u] || (blocked && blocked[edgeIds[k]])) continue;
        if (!oneWay[w] || outdoor[w] || roomOf[w] < 0 || !circulation[roomOf[w]]) continue;
        seen[w] = 1;
        stack.push(w);
      }
    }
    let tip = piece[0], mouth = piece[0];
    for (const u of piece) {
      if (depth[u] > depth[tip]) tip = u;
      if (depth[u] < depth[mouth]) mouth = u;
    }
    const length = depth[tip];
    if (length < MIN_DEAD_END_M) continue;
    let width = Infinity;
    if (widthAt) for (const u of piece) if (kinds[u] !== KIND_DOOR && widthAt[u] > 0) width = Math.min(width, widthAt[u]);
    const exempt = Number.isFinite(width) && length < DEAD_END_WIDTHS * width;
    corridors.push({
      length,
      width: Number.isFinite(width) ? width : null,
      tip: [P[tip * 3], P[tip * 3 + 1], P[tip * 3 + 2]],
      mouth: [P[mouth * 3], P[mouth * 3 + 1], P[mouth * 3 + 2]],
      room: roomOf[tip],
      name: rooms[roomOf[tip]]?.name || null,
      nodes: piece,
      over: !exempt && length > limit,
      near: !exempt && length <= limit && length >= limit * (1 - NEAR_LIMIT),
      exempt,
    });
  }
  corridors.sort((a, b) => b.length - a.length);
  // Rooms: their longest common path, against Table 1006.2.1 by occupant load.
  const roomPaths = new Map();
  for (let v = 0; v < n; v += 1) {
    const r = roomOf[v];
    if (r < 0 || circulation[r] || outdoor[v] || !Number.isFinite(depth[v])) continue;
    const at = roomPaths.get(r);
    if (at === undefined || depth[v] > depth[at]) roomPaths.set(r, v);
  }
  const roomList = [...roomPaths].map(([r, v]) => {
    const load = Math.ceil((rooms[r]?.area || 0) / occupantArea);
    const lim = sprinklered ? COMMON_PATH_LIMIT.sprinklered : load <= COMMON_PATH_LIMIT.fewOccupants ? COMMON_PATH_LIMIT.few : COMMON_PATH_LIMIT.many;
    const length = depth[v];
    return { room: r, name: rooms[r]?.name || null, length, limit: lim, occupants: load, at: [P[v * 3], P[v * 3 + 1], P[v * 3 + 2]], over: length > lim, near: length <= lim && length >= lim * (1 - NEAR_LIMIT) };
  });
  roomList.sort((a, b) => b.length - a.length);
  // One-way floor in no room: whether it is a corridor or a room cannot be told, so its longest walk stands against both limits.
  // Floor open to the sky is left out: a patio, a terrace or a roof is neither.
  let bare = null;
  const inNoRoom = (v) => oneWay[v] && !outdoor[v] && !graph.openAir?.[v] && roomOf[v] < 0 && storeyOf[v] >= 0;
  for (let v = 0; v < n; v += 1) {
    if (seen[v] || !inNoRoom(v) || !Number.isFinite(depth[v])) continue;
    const piece = [v];
    seen[v] = 1;
    let area = 0, tip = v;
    for (let i = 0; i < piece.length; i += 1) {
      const u = piece[i];
      area += nodeAreaWeight(graph, u) * (graph.spacing || 0.5) ** 2;
      if (depth[u] > depth[tip]) tip = u;
      for (let k = indptr[u]; k < indptr[u + 1]; k += 1) {
        const w = neighbours[k];
        if (seen[w] || !inNoRoom(w) || storeyOf[w] !== storeyOf[u] || (blocked && blocked[edgeIds[k]])) continue;
        seen[w] = 1;
        piece.push(w);
      }
    }
    if (area >= FLOOR_ONLY_M2 && (!bare || depth[tip] > bare.length)) bare = { length: depth[tip], at: [P[tip * 3], P[tip * 3 + 1], P[tip * 3 + 2]], area };
  }
  if (bare) {
    bare.room = sprinklered ? COMMON_PATH_LIMIT.sprinklered : COMMON_PATH_LIMIT.few;
    bare.few = sprinklered ? null : COMMON_PATH_LIMIT.fewOccupants; // the longer room limit is for this many people at most
    bare.status = bare.length > Math.max(limit, bare.room) ? "past both" : bare.length <= limit ? "within both" : "cannot tell";
  }
  let ways = 0, floor = 0;
  for (let v = 0; v < n; v += 1) {
    if (storeyOf[v] < 0 || kinds[v] === KIND_DOOR || outdoor[v] || !Number.isFinite(common[v])) continue;
    floor += 1;
    if (oneWay[v]) ways += 1;
  }
  return { corridors, rooms: roomList, spaces: rooms.length, judged: roomOf.some((r) => r >= 0), bare, limit, oneWayShare: floor ? ways / floor : 0, depth };
}

/**
 * Doors no way out can do without: each door of the building shut in turn, and
 * the rooms that then have no way out at all, by any other door, opening or
 * stair. Rooms are read through the pieces of floor that lie in them
 * (shutDoors.js), so an open-plan flat is one place, and a hall no IfcSpace
 * covers still leads on. A room counts once CUT_OFF of its floor that had a way
 * out has lost it. `floorOnly`: doors behind which only floor in no room is cut
 * off, FLOOR_ONLY_M2 of it or more, with how much.
 */
export function criticalDoors(base) {
  const { n, roomOf, rooms, kinds, storeyOf, graph, outdoor } = base;
  const parts = buildingParts(base);
  const exterior = graph.exterior || null;
  const cell = (graph.spacing || 0.5) ** 2;
  // How much of each room lies in each part; a room with no floor place of its own is where its doors are.
  const lies = rooms.map(() => new Map());
  const roomless = new Float64Array(parts.count);
  const count = (v) => {
    const at = lies[roomOf[v]], p = parts.partOf[v];
    if (p >= 0) at.set(p, (at.get(p) || 0) + 1);
  };
  for (let v = 0; v < n; v += 1) {
    const p = parts.partOf[v];
    if (kinds[v] !== 0 || storeyOf[v] < 0 || outdoor[v] || p < 0 || parts.door[p] >= 0) continue;
    if (roomOf[v] < 0) roomless[p] += nodeAreaWeight(graph, v) * cell;
    else if (!exterior?.[v]) count(v);
  }
  const bare = lies.map((at) => !at.size);
  for (let v = 0; v < n; v += 1) if (roomOf[v] >= 0 && bare[roomOf[v]] && !exterior?.[v]) count(v);

  const open = partsWithWayOut(base, null, { loose: true });
  const shut = new Uint8Array(parts.count);
  const P = graph.nodes;
  const doors = [], floorOnly = [];
  for (let d = 0; d < parts.count; d += 1) {
    if (parts.door[d] < 0 || !open[d]) continue;
    shut[d] = 1;
    const still = partsWithWayOut(base, shut, { loose: true });
    shut[d] = 0;
    const behind = [];
    lies.forEach((at, r) => {
      let had = 0, lost = 0;
      for (const [p, places] of at) if (open[p]) {
        had += places;
        if (!still[p]) lost += places;
      }
      if (had && lost >= CUT_OFF * had) behind.push(r);
    });
    const door = parts.door[d];
    const position = [P[door * 3], P[door * 3 + 1], P[door * 3 + 2]];
    if (behind.length) {
      doors.push({ door, position, rooms: behind, area: behind.reduce((sum, r) => sum + (rooms[r]?.area || 0), 0), names: behind.map((r) => rooms[r]?.name).filter(Boolean) });
      continue;
    }
    let area = 0;
    for (let p = 0; p < parts.count; p += 1) if (open[p] && !still[p]) area += roomless[p];
    if (area >= FLOOR_ONLY_M2) floorOnly.push({ door, position, area });
  }
  doors.sort((x, y) => y.rooms.length - x.rooms.length || y.area - x.area);
  floorOnly.sort((x, y) => y.area - x.area);
  return { doors, suites: doors.filter((d) => d.rooms.length >= 2), floorOnly, rooms: rooms.length };
}

/**
 * The egress map: the field with every exit open, each room's worst walk and
 * route, the catchments, the contours, the near-limit list, the sweep and
 * cascade, the common paths and dead ends, and the critical doors.
 */
export function egressMap(graph, { exits = [], levels = [], useWalls = true, streetElevation = null, rooms = null, doorNames = null, limit = Infinity, sprinklered = false, occupantArea = 9, widthAt = null, rounds = 6, contourStep = 5, onProgress = null } = {}) {
  const t0 = typeof performance !== "undefined" ? performance.now() : Date.now();
  const base = prepareEgress(graph, { exits, levels, useWalls, streetElevation, rooms, doorNames });
  const nodes = floorNodes(base);
  const cell = (graph.spacing || 0.5) ** 2;
  const field = exitField(base);
  const P = graph.nodes;
  const where = (v) => [P[v * 3], P[v * 3 + 1], P[v * 3 + 2]];
  const roomList = roomWorst(base, field).map((r) => ({
    ...r,
    exitLabel: r.exit >= 0 ? base.groups[r.exit].label : null,
    // The exit of the room's longest walk, also where part of the room reaches none.
    reachedLabel: r.reachedExit >= 0 ? base.groups[r.reachedExit].label : null,
    at: where(r.node),
    route: Number.isFinite(r.dist) ? routeOf(field, r.node) : [],
    near: Number.isFinite(limit) && r.dist <= limit && r.dist >= limit * (1 - NEAR_LIMIT),
    over: r.dist > limit,
  }));
  roomList.sort((a, b) => (Number.isFinite(b.dist) ? b.dist : 1e9) - (Number.isFinite(a.dist) ? a.dist : 1e9));
  const catchment = base.groups.map(() => ({ area: 0, rooms: 0 }));
  for (const v of nodes) if (field.exit[v] >= 0) catchment[field.exit[v]].area += nodeAreaWeight(base.graph, v) * cell;
  for (const r of roomList) {
    const ex = r.reachedExit >= 0 ? r.reachedExit : r.exit;
    if (ex >= 0) catchment[ex].rooms += 1;
  }
  const sweep = exitSweep(base, { limit, rounds, onProgress });
  const common = commonPaths(base);
  const dead = common ? deadEnds(base, common, { sprinklered, widthAt, occupantArea }) : null;
  const critical = criticalDoors(base);
  const total = summary(base, field, nodes, limit, cell);
  return {
    exits: base.groups.map((g, i) => ({ label: g.label, kind: g.kind, position: g.position || null, catchment: catchment[i], live: g.nodes.length > 0 })),
    field: { dist: Float32Array.from(field.dist), exit: field.exit },
    summary: total,
    rooms: roomList,
    contours: contours(base, field.dist, { step: contourStep }),
    sweep,
    common: common ? Float32Array.from(common) : null,
    deadEnds: dead,
    critical,
    limit,
    ms: (typeof performance !== "undefined" ? performance.now() : Date.now()) - t0,
  };
}
