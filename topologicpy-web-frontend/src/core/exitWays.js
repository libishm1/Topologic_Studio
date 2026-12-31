/**
 * Ways off a storey for the exit count (codeCheck.js): ramps, and how many of
 * a storey's ways can be used at once.
 *
 * - `rampRuns`: a ramp is sampled as floor (lattice.js), so nothing marked it
 *   as a way off its storey, and a storey reached by a ramp read "0 exits". A
 *   run of sloping floor that rises 0.3 m or more and links two storeys is a
 *   ramp. A split level (a step between two flat floors) is not one.
 * - `separateWays`: two stairs that come down to a storey with one stair on
 *   are one way out, not two. A small maximum flow counts the ways that share
 *   no stair and no ramp all the way to an exit door, open ground or a flight
 *   with no floor at its foot.
 */

const KIND_FLOOR = 0;
const KIND_STAIR = 1;
const KIND_DOOR = 2;

/** The steepest ramp counted as a way out: 1 in 12 (with 2% for the grid's rounding). */
export const RAMP_EGRESS = Object.freeze({ slope: 1 / 12, tolerance: 1.02, clause: "IBC 2021 1012.2: 1 in 12 at most on a means of egress" });

/** A link climbs like a ramp between 2% and 15 degrees. */
const LEAST_SLOPE = 0.02;
const MOST_SLOPE = 0.27;
/** A run that rises less than this, m, is a threshold or a drain slope. */
const LEAST_RISE = 0.3;

/**
 * The ramps that link two storeys.
 *
 * @returns {{rampOf: Int32Array, slopes: number[]}|null}  each node's run or -1,
 *          each run's slope (rise over going, the median of its places); null
 *          when no floor link changes storey
 */
export function rampRuns(graph, { storeyOf, indptr, neighbours, edgeIds, blocked, up, h0, h1 }) {
  const n = storeyOf.length, P = graph.nodes, kinds = graph.kinds || new Uint8Array(n);
  const floor = (v) => kinds[v] === KIND_FLOOR && storeyOf[v] >= 0;
  const open = (k) => !(blocked && blocked[edgeIds[k]]);
  const between = [];
  for (let v = 0; v < n; v += 1) {
    if (!floor(v)) continue;
    for (let k = indptr[v]; k < indptr[v + 1]; k += 1) {
      const w = neighbours[k];
      if (floor(w) && storeyOf[w] !== storeyOf[v] && open(k)) {
        between.push(v);
        break;
      }
    }
  }
  if (!between.length) return null;
  const slopeOf = (v, w) => Math.abs(P[w * 3 + up] - P[v * 3 + up]) / Math.max(0.05, Math.hypot(P[w * 3 + h0] - P[v * 3 + h0], P[w * 3 + h1] - P[v * 3 + h1]));
  const rampOf = new Int32Array(n).fill(-1);
  const slopes = [];
  const seen = new Uint8Array(n);
  for (const start of between) {
    if (seen[start]) continue;
    seen[start] = 1;
    const run = [start];
    let lo = Infinity, hi = -Infinity;
    for (let i = 0; i < run.length; i += 1) {
      const v = run[i], y = P[v * 3 + up];
      if (y < lo) lo = y;
      if (y > hi) hi = y;
      for (let k = indptr[v]; k < indptr[v + 1]; k += 1) {
        const w = neighbours[k];
        if (seen[w] || !floor(w) || !open(k)) continue;
        const slope = slopeOf(v, w);
        if (slope < LEAST_SLOPE || slope > MOST_SLOPE) continue;
        seen[w] = 1;
        run.push(w);
      }
    }
    if (hi - lo < LEAST_RISE) continue;
    const id = slopes.length;
    for (const v of run) rampOf[v] = id;
    // The steepest way at each place, from a plane through it and its neighbours on the ramp.
    const steep = [];
    for (const v of run) {
      if (graph.wallFace?.[v]) continue;
      let xx = 0, xy = 0, yy = 0, xh = 0, yh = 0;
      for (let k = indptr[v]; k < indptr[v + 1]; k += 1) {
        const w = neighbours[k];
        if (rampOf[w] !== id || graph.wallFace?.[w] || !open(k)) continue;
        const x = P[w * 3 + h0] - P[v * 3 + h0], y = P[w * 3 + h1] - P[v * 3 + h1], h = P[w * 3 + up] - P[v * 3 + up];
        xx += x * x;
        xy += x * y;
        yy += y * y;
        xh += x * h;
        yh += y * h;
      }
      const det = xx * yy - xy * xy;
      if (det > 1e-6 * (xx + yy) ** 2) steep.push(Math.hypot((xh * yy - yh * xy) / det, (yh * xx - xh * xy) / det));
      else if (xx + yy > 0) steep.push(Math.hypot(xh, yh) / (xx + yy));
    }
    steep.sort((a, b) => a - b);
    slopes.push(steep.length ? steep[steep.length >> 1] : 0);
  }
  return slopes.length ? { rampOf, slopes } : null;
}

/**
 * A counter of separate ways out. The graph is reduced to its parts: a floor,
 * and each stair or ramp, which one way out at a time may use.
 *
 * @param {object} net  the walkable graph as codeCheck.js reads it:
 *   n, kinds, indptr, neighbours, edgeIds, blocked, storeyOf, floorComp and
 *   stairPiece; walkStoreyOf(v); closed(v): floor no way out may cross;
 *   inner(p): steps inside one storey, which count as its floor; ends(v): an
 *   exit door or open ground; looseEnd(p): a flight that leads outdoors with
 *   no floor drawn at its foot; rampOf: each node's ramp or -1, or null
 * @returns {(s: number, ways: Array<string[]>) => number}  how many of the
 *   ways off storey `s`, each a list of ids ("stair p", "ramp r", "door v"),
 *   can be used at once
 */
export function separateWays(net) {
  let parts = null;
  const build = () => {
    const { n, kinds, indptr, neighbours, edgeIds, blocked, storeyOf, floorComp, stairPiece, walkStoreyOf, closed, inner, ends, looseEnd, rampOf } = net;
    const number = new Map(), list = [];
    const part = (name, storey, single) => {
      let id = number.get(name);
      if (id === undefined) {
        number.set(name, (id = list.length));
        list.push({ storey, single, out: false, to: new Set() });
      }
      return id;
    };
    const partOf = (v) => {
      const p = stairPiece[v];
      if (p >= 0 && !inner(p)) return part(`stair ${p}`, -1, true);
      return part(storeyOf[v] >= 0 ? `floor ${floorComp[v]}` : p >= 0 ? `steps ${p}` : `place ${v}`, walkStoreyOf(v), false);
    };
    const join = (a, b) => {
      if (a === b) return;
      list[a].to.add(b);
      list[b].to.add(a);
    };
    const walked = (v) => (kinds[v] === KIND_FLOOR || kinds[v] === KIND_DOOR || kinds[v] === KIND_STAIR) && !closed(v);
    for (let v = 0; v < n; v += 1) {
      if (!walked(v)) continue;
      const a = partOf(v);
      if (ends(v) || (stairPiece[v] >= 0 && looseEnd(stairPiece[v]))) list[a].out = true;
      for (let k = indptr[v]; k < indptr[v + 1]; k += 1) {
        const w = neighbours[k];
        if (w < v || !walked(w) || (blocked && blocked[edgeIds[k]])) continue;
        const b = partOf(w);
        const ramp = rampOf && storeyOf[v] >= 0 && storeyOf[w] >= 0 && storeyOf[v] !== storeyOf[w] ? Math.max(rampOf[v], rampOf[w]) : -1;
        if (ramp < 0) join(a, b);
        else {
          const r = part(`ramp ${ramp}`, -1, true);
          join(a, r);
          join(r, b);
        }
      }
    }
    return { number, list };
  };
  return (s, ways) => {
    if (ways.length < 2) return ways.length;
    parts ||= build();
    const { number, list } = parts;
    // Maximum flow. Part i is entered at 2i and left at 2i + 1; an arc and the
    // way back along it have numbers that differ in the last bit.
    const many = ways.length, S = 2 * list.length + many, T = S + 1;
    const from = Array.from({ length: T + 1 }, () => []), to = [], room = [];
    const arc = (a, b, c) => {
      from[a].push(to.length);
      from[b].push(to.length + 1);
      to.push(b, a);
      room.push(c, 0);
    };
    const used = (p) => p.single || p.storey !== s;
    list.forEach((p, i) => {
      if (!used(p)) return;
      arc(2 * i, 2 * i + 1, p.single ? 1 : many);
      if (p.out) arc(2 * i + 1, T, many);
      for (const q of p.to) if (used(list[q])) arc(2 * i + 1, 2 * q, many);
    });
    ways.forEach((ids, w) => {
      arc(S, 2 * list.length + w, 1);
      for (const id of ids) {
        if (id.startsWith("door ")) arc(2 * list.length + w, T, 1);
        else if (number.has(id)) arc(2 * list.length + w, 2 * number.get(id), 1);
      }
    });
    for (let count = 0; ; count += 1) {
      const by = new Int32Array(T + 1).fill(-1);
      const queue = [S];
      for (let i = 0; i < queue.length && by[T] < 0; i += 1) {
        for (const e of from[queue[i]]) {
          if (!room[e] || by[to[e]] >= 0 || to[e] === S) continue;
          by[to[e]] = e;
          queue.push(to[e]);
        }
      }
      if (by[T] < 0) return count;
      for (let v = T; v !== S; v = to[by[v] ^ 1]) {
        room[by[v]] -= 1;
        room[by[v] ^ 1] += 1;
      }
    }
  };
}
