/**
 * Sprinkler heads for one storey of a model without rooms (sprinklers.js
 * layoutStoreys), from its walkable places and the walls the walkable graph
 * was blocked with.
 *
 * The parts of the floor between doors stand for the rooms: each has its own
 * grid of bays, none wider than one head may protect. A bay keeps a head at
 * its middle where clear floor reaches it; the head then holds only the places
 * it sees past the walls (straighten.js lineClear). The other places go to a
 * head already laid that sees them within reach and has area to spare, else to
 * a new head at the place nearest their middle. So a head never stands in a
 * wall or in a courtyard, and every small room gets its own. A head whose
 * places others can take is dropped again, and one against a wall, or nearer
 * another in its sight than the rules allow, is moved where a place suits or
 * made one with its neighbour; the caller reports those left.
 */
import { csr } from "./route.js";
import { doorways } from "./shutDoors.js";
import { lineClear, nearWall } from "./straighten.js";

const EPS = 1e-6;
/** A part of the floor smaller than this (m²) goes to the heads that see it first. */
const SMALL_PART = 1;
/** A bay whose floor spans less than this share of it is only partly floor. */
const PART_BAY = 0.8;

/** The links that go through a doorway, on a fine grid beside the door's own node too. */
export function doorwayLinks(graph) {
  const n = graph.nodes.length / 3;
  const up = "xyz".indexOf(graph.upAxis || "y");
  const [h0, h1] = [0, 1, 2].filter((c) => c !== up);
  if (!graph.edges?.length || !graph.doors?.length) return new Set();
  return new Set(doorways({ graph, n, kinds: graph.kinds || new Uint8Array(n), ...csr(graph), up, h0, h1 }).flatMap((d) => d.links));
}

/**
 * The places joined by links no wall blocks and that go through no doorway,
 * largest part first. `inside`: 1 for each place that counts; `cut`: doorwayLinks.
 */
export function floorParts(graph, inside, cut = new Set()) {
  const root = Int32Array.from(inside, (on, v) => (on ? v : -1));
  const find = (v) => {
    while (root[v] !== v) v = root[v] = root[root[v]];
    return v;
  };
  const E = graph.edges;
  if (E?.length) {
    for (let e = 0; e < E.length / 2; e += 1) {
      const a = E[e * 2], b = E[e * 2 + 1];
      if (inside[a] && inside[b] && !graph.blocked?.[e] && !cut.has(e)) root[find(a)] = find(b);
    }
  }
  const parts = new Map();
  for (let v = 0; v < root.length; v += 1) {
    if (root[v] < 0) continue;
    const r = E?.length ? find(v) : 0;
    if (!parts.has(r)) parts.set(r, []);
    parts.get(r).push(v);
  }
  return [...parts.values()].sort((a, b) => b.length - a.length);
}

/**
 * @param {object} graph   nodes, sections, spacing, wallFace
 * @param {number[][]} parts  the storey's places, by the part of the floor they lie in (floorParts)
 * @param {{at: (v) => number[], toPlan: (u, w) => number[], height: (v, a, b) => number[]}} frame
 *        at: a node's place along the bays' axes; toPlan: such a place in plan;
 *        height: a plan point at node v's height, as the graph's nodes are
 * @param {{side, span, area, between, fromWall}} rule  a bay's largest side, the
 *        farthest two heads may stand apart, the most one protects (m²), the least
 *        between two and from a wall
 * @returns {{heads: Array<{u, w, a, b, box: number[], nodes: number[]}>, close: number, walled: number, unseen: number, unknown: number}}
 *          box: what the head protects, [u0, u1, w0, w1]; close: heads nearer
 *          another in sight than `between`; walled: heads nearer a wall than
 *          `fromWall`; unseen, unknown: places with a wall before their head, and
 *          those where no walls are known
 */
export function storeyHeads(graph, parts, { at: placeOf, toPlan, height }, { side, span, area: most, between, fromWall }) {
  const spacing = graph.spacing || 0.5;
  // A place stands for half a step round it; one against a wall ends there.
  const pad = (v) => (graph.wallFace?.[v] ? 0 : spacing / 2);
  // The nodes along the walls' faces stand for no floor of their own (codeCheck.js
  // nodeAreaWeight): they say how far a room goes, and need no head for themselves.
  const floor = (v) => !graph.wallFace?.[v];
  // A place too near a wall for a head to hang over it.
  const tight = new Map();
  const byWall = (v) => {
    if (!tight.has(v)) tight.set(v, Boolean(graph.wallFace?.[v]) || nearWall(graph, v, fromWall));
    return tight.get(v);
  };
  // Places and heads by squares of the plan, so each looks only round itself.
  const places = parts.flat();
  const plan = new Map(places.map((v) => [v, placeOf(v)]));
  const at = (v) => plan.get(v);
  const cellOf = (i, j) => i * 1048576 + j;
  const cells = { places: new Map(), heads: new Map() };
  const put = (map, u, w, item) => {
    const k = cellOf(Math.floor(u / span), Math.floor(w / span));
    if (!map.has(k)) map.set(k, []);
    map.get(k).push(item);
  };
  /** What lies within `span` of (u, w) along both axes, and some beyond. */
  const round = (map, u, w) => {
    const out = [], i = Math.floor(u / span), j = Math.floor(w / span);
    for (let a = i - 1; a <= i + 1; a += 1) for (let b = j - 1; b <= j + 1; b += 1) for (const x of map.get(cellOf(a, b)) || []) out.push(x);
    return out;
  };
  for (const v of places) put(cells.places, ...at(v), v);
  const placesRound = (u, w) => round(cells.places, u, w);
  let laid = [];
  const headsRound = (u, w) => round(cells.heads, u, w).sort((x, y) => x.order - y.order);
  const add = (x) => {
    laid.push(x);
    put(cells.heads, x.u, x.w, x);
  };
  const drop = (x) => {
    const list = cells.heads.get(cellOf(Math.floor(x.u / span), Math.floor(x.w / span)));
    list.splice(list.indexOf(x), 1);
  };
  let laidSoFar = 0;
  // Whether a place sees a head: true, false, or null with no walls to tell by.
  const seen = (v, x) => lineClear(graph, v, height(v, x.a, x.b));
  const grown = (box, v) => {
    const [p, q] = at(v), r = pad(v);
    return [Math.min(box[0], p - r), Math.max(box[1], p + r), Math.min(box[2], q - r), Math.max(box[3], q + r)];
  };
  const boxOf = (list) => list.reduce(grown, [Infinity, -Infinity, Infinity, -Infinity]);
  const areaOf = (box) => (box[1] - box[0]) * (box[3] - box[2]);
  // The place of a list nearest (u, w), one by a wall only where there is
  // no other; of two as near, the same one however the building is turned.
  const nearest = (list, u, w) => {
    let best = null;
    for (const v of list) {
      const [p, q] = at(v), d = Math.hypot(p - u, q - w) + (byWall(v) ? side : 0);
      const less = !best || d < best.d - EPS || (d < best.d + EPS && (q < best.q - EPS || (q < best.q + EPS && p < best.p)));
      if (less) best = { v, d, p, q };
    }
    return best;
  };
  const crowded = (u, w, v, but = []) => headsRound(u, w).some((x) => !but.includes(x) && Math.hypot(x.u - u, x.w - w) < between - EPS && seen(v, x) !== false);
  // Whether a head at (u, w) reaches the whole of a box from within `reach` along both axes.
  const spans = (u, w, box, reach = span / 2) => Math.max(u - box[0], box[1] - u, w - box[2], box[3] - w) <= reach + EPS;
  const clipped = (box, to) => (to ? [Math.max(box[0], to[0]), Math.min(box[1], to[1]), Math.max(box[2], to[2]), Math.min(box[3], to[3])] : box);
  // A place given to a head already laid; `given` keeps what each had before.
  const take = (v, given = null) => headsRound(...at(v)).some((x) => {
    const box = grown(x.box, v);
    if (areaOf(box) > most + EPS || !spans(x.u, x.w, box) || seen(v, x) === false) return false;
    given?.push([x, x.box]);
    x.box = box;
    x.nodes.push(v);
    return true;
  });
  // A head for the places of a list it sees and reaches, in a bay or not; the others are answered.
  const lay = (u, w, by, list, reach, bay = null) => {
    const [a, b] = toPlan(u, w);
    const x = { u, w, a, b, by, nodes: [], box: null, bay: Boolean(bay), order: (laidSoFar += 1) };
    const rest = [];
    const none = [Infinity, -Infinity, Infinity, -Infinity];
    for (const v of list) (v === by || (spans(u, w, clipped(grown(none, v), bay), reach) && seen(v, x) !== false) ? x.nodes : rest).push(v);
    x.box = clipped(boxOf(x.nodes), bay);
    add(x);
    return rest;
  };

  // The middle of each bay first, where there is clear floor; then what those heads do not see.
  const left = [];
  for (const part of parts) {
    if (part.length * spacing ** 2 < SMALL_PART) {
      left.push(part);
      continue;
    }
    const box = boxOf(part);
    const count = [box[1] - box[0], box[3] - box[2]].map((l) => Math.max(1, Math.ceil(l / side - EPS)));
    const step = [(box[1] - box[0]) / count[0], (box[3] - box[2]) / count[1]];
    const bays = new Map();
    for (const v of part) {
      const [p, q] = at(v);
      const i = Math.min(count[0] - 1, Math.floor((p - box[0]) / step[0])), j = Math.min(count[1] - 1, Math.floor((q - box[2]) / step[1]));
      const k = j * count[0] + i;
      if (!bays.has(k)) bays.set(k, []);
      bays.get(k).push(v);
    }
    for (const [k, nodes] of [...bays].sort((x, y) => x[0] - y[0])) {
      const u0 = box[0] + (k % count[0]) * step[0], w0 = box[2] + Math.floor(k / count[0]) * step[1];
      const bay = [u0, u0 + step[0], w0, w0 + step[1]];
      // The bay's middle, or, partly off the floor, the middle of the floor in it.
      const own = clipped(boxOf(nodes), bay);
      const [l, r, f, n] = areaOf(own) < PART_BAY * step[0] * step[1] ? own : bay;
      const u = (l + r) / 2, w = (f + n) / 2;
      const mid = nearest(nodes, u, w);
      const [a, b] = toPlan(u, w);
      const rest = mid.d <= 0.75 * spacing && !nearWall(graph, mid.v, fromWall, a, b) && seen(mid.v, { a, b }) !== false ? lay(u, w, mid.v, nodes, span / 2, bay) : nodes;
      if (rest.length) left.push(rest);
    }
  }
  for (let list of left.sort((x, y) => y.length - x.length)) {
    while ((list = list.filter((v) => !take(v))).some(floor)) {
      const box = boxOf(list);
      const apart = list.filter((v) => !crowded(...at(v), v));
      const own = nearest(apart.length ? apart : list, (box[0] + box[1]) / 2, (box[2] + box[3]) / 2);
      list = lay(own.p, own.q, own.v, list, side / 2);
    }
  }

  // Heads whose places the others can take, those with the fewest first.
  for (const x of laid.slice().sort((p, q) => p.nodes.length - q.nodes.length)) {
    const given = [];
    drop(x);
    if (x.nodes.every((v) => take(v, given) || !floor(v))) {
      x.gone = true;
      continue;
    }
    for (const [y, box] of given.reverse()) {
      y.box = box;
      y.nodes.pop();
    }
    put(cells.heads, x.u, x.w, x);
  }
  laid = laid.filter((x) => !x.gone);
  // One by a wall or too near another: to the nearest place that holds all it
  // holds, clear of both; else one head for it and a neighbour together.
  const move = (x, nodes, box, but) => {
    const fit = placesRound(x.u, x.w).filter((v) => {
      const [p, q] = at(v);
      if (Math.max(Math.abs(p - x.u), Math.abs(q - x.w)) > span || !spans(p, q, box) || byWall(v)) return false;
      const [a, b] = toPlan(p, q);
      return nodes.every((n) => seen(n, { a, b }) !== false) && !crowded(p, q, v, but);
    });
    if (!fit.length) return false;
    const { v, p, q } = nearest(fit, x.u, x.w);
    const [a, b] = toPlan(p, q);
    drop(x);
    Object.assign(x, { u: p, w: q, a, b, by: v, nodes, box });
    put(cells.heads, p, q, x);
    return true;
  };
  for (const x of laid) {
    if (x.gone) continue;
    const tooNear = crowded(x.u, x.w, x.by, [x]);
    if ((!tooNear && !nearWall(graph, x.by, fromWall, x.a, x.b)) || move(x, x.nodes, x.box, [x]) || !tooNear) continue;
    const y = headsRound(x.u, x.w).find((h) => {
      if (h === x || Math.hypot(h.u - x.u, h.w - x.w) >= between) return false;
      const box = [Math.min(x.box[0], h.box[0]), Math.max(x.box[1], h.box[1]), Math.min(x.box[2], h.box[2]), Math.max(x.box[3], h.box[3])];
      return areaOf(box) <= most + EPS && move(x, [...x.nodes, ...h.nodes], box, [x, h]);
    });
    if (!y) continue;
    y.gone = true;
    drop(y);
  }
  laid = laid.filter((x) => !x.gone);
  // Outside the bays a head's water falls on all the floor it sees within reach, not only on the places left to it.
  for (const x of laid) {
    if (x.bay) continue;
    const near = placesRound(x.u, x.w)
      .map((v) => {
        const [p, q] = at(v);
        return { v, d: Math.round(Math.max(Math.abs(p - x.u), Math.abs(q - x.w)) * 1e4), p, q };
      })
      .filter(({ d }) => d <= (span / 2) * 1e4)
      .sort((m, n) => m.d - n.d || m.q - n.q || m.p - n.p);
    x.box = [Math.min(x.box[0], x.u - spacing / 2), Math.max(x.box[1], x.u + spacing / 2), Math.min(x.box[2], x.w - spacing / 2), Math.max(x.box[3], x.w + spacing / 2)];
    for (const { v } of near) {
      const box = grown(x.box, v);
      if (areaOf(box) <= most + EPS && spans(x.u, x.w, box) && seen(v, x) !== false) x.box = box;
    }
  }

  let close = 0, walled = 0, unseen = 0, unknown = 0;
  for (const x of laid) {
    if (nearWall(graph, x.by, fromWall, x.a, x.b)) walled += 1;
    if (crowded(x.u, x.w, x.by, [x])) close += 1;
    for (const v of x.nodes) {
      const c = seen(v, x);
      if (c === false) unseen += 1;
      else if (c === null) unknown += 1;
    }
  }
  return { heads: laid.map(({ u, w, a, b, box, nodes }) => ({ u, w, a, b, box, nodes })), close, walled, unseen, unknown };
}
