/**
 * What the measuring grid of one storey does not hold and the walkable graph
 * does, for the wheelchair audit (egressRun.js): where one steps out of a lift,
 * how wide a stair is, the walk over steps inside the storey, and which lift
 * stops are one lift. `ctx`: the graph, prepareEgress's `base`, the plan axes
 * ha and hb, the axis that is up, the rooms and the stairs as drawn.
 */
import { cellsNear } from "./floorRaster.js";
import { gapAt } from "./passageWidth.js";
import { stairPatches } from "./stairs.js";
const KIND_DOOR = 2;
const KIND_LIFT = 3;

/** Metres, along the graph's links, within which a lift's landing is looked for. */
const LANDING_WALK = 6;
/** Metres, straight, to the nearest floor of a lift whose shaft the graph shows no way out of. */
const LANDING_REACH = 4;

/** Each lift node's shaft: a lift's stops stand over one another, whatever the floor heights beside it. */
export function liftShafts(graph, ha, hb) {
  const P = graph.nodes, of = new Map(), at = [];
  for (let v = 0; v < P.length / 3; v += 1) {
    if (graph.kinds?.[v] !== KIND_LIFT) continue;
    const x = P[v * 3 + ha], y = P[v * 3 + hb];
    let g = at.findIndex((q) => Math.hypot(q[0] - x, q[1] - y) < 0.5);
    if (g < 0) g = at.push([x, y]) - 1;
    of.set(v, g);
  }
  return { of, count: at.length };
}

/** Where segments p-q and a-b cross in plan, or null; at the very end of a-b too, so that two walls drawn end to end leave no gap between them. */
function crossing([px, py, qx, qy], ax, ay, bx, by) {
  const ux = qx - px, uy = qy - py, vx = bx - ax, vy = by - ay, d = ux * vy - uy * vx;
  const t = ((ax - px) * vy - (ay - py) * vx) / d, f = ((ax - px) * uy - (ay - py) * ux) / d;
  return t > 1e-6 && t < 1 - 1e-6 && f > -1e-6 && f < 1 + 1e-6 ? [px + t * ux, py + t * uy] : null;
}

/** The leaves that the graph's link from node u to node w passes through: where, and the leaf. The link need not go by the door's own node. */
function leavesPassed({ graph, ha, hb }, R, u, w) {
  const P = graph.nodes, line = [P[u * 3 + ha], P[u * 3 + hb], P[w * 3 + ha], P[w * 3 + hb]];
  return R.doors.map((q) => ({ q, at: crossing(line, q.x - q.half * q.ux, q.y - q.half * q.uy, q.x + q.half * q.ux, q.y + q.half * q.uy) })).filter((c) => c.at);
}

/** Whether a wall stands between nodes u and w, with none of the doors `passed` in it (some exporters leave the wall whole at a door). */
function throughWall({ graph, ha, hb }, R, u, w, passed) {
  const P = graph.nodes, line = [P[u * 3 + ha], P[u * 3 + hb], P[w * 3 + ha], P[w * 3 + hb]];
  return R.outlines.some((cut) => {
    for (let k = 0; k < cut.length; k += 4) {
      const at = crossing(line, cut[k], cut[k + 1], cut[k + 2], cut[k + 3]);
      if (at && !passed.some((p) => Math.hypot(p.at[0] - at[0], p.at[1] - at[1]) < 0.35)) return true;
    }
    return false;
  });
}

/**
 * Where one steps out of lift node v: the nearest floor by the graph's open
 * links that is outside the lift's own room and outline, with the doors passed
 * on the way. The shaft itself often has no floor, or one drawn a few
 * centimetres off the landing's. `unsure`: the model shows no way out of the
 * shaft, and the lift may open to any side of it: the nearest floor through
 * its wall on each. Empty where there is none.
 */
export function liftLandings(ctx, R, s, v) {
  const { graph, base, ha, hb, rooms } = ctx;
  const P = graph.nodes, kinds = graph.kinds, { storeyOf } = base;
  const cellOf = (u) => {
    const i = Math.floor((P[u * 3 + ha] - R.a0) / R.cell), j = Math.floor((P[u * 3 + hb] - R.b0) / R.cell);
    return i >= 0 && j >= 0 && i < R.w && j < R.h ? j * R.w + i : -1;
  };
  const apart = (u, x, y) => Math.hypot(P[u * 3 + ha] - x, P[u * 3 + hb] - y);
  const box = (graph.cores || []).map((c) => c.outline).find((q) => q && apart(v, q.x, q.y) < 0.5);
  // The room it stands in is its shaft only if it is about the lift's size, not a lobby or an office around it.
  const at = cellOf(v), size = box ? 4 * box.along * box.across : 4;
  const shaft = at >= 0 && R.room[at] >= 0 && rooms[R.room[at]].area <= 3 * size ? R.room[at] : -1;
  const lands = (u) => {
    const c = cellOf(u);
    if (kinds[u] === KIND_DOOR || c < 0 || !R.body[c] || (shaft >= 0 && R.room[c] === shaft)) return false;
    if (!box) return true;
    const dx = P[u * 3 + ha] - box.x, dy = P[u * 3 + hb] - box.y;
    return Math.abs(dx * box.ux + dy * box.uy) > box.along || Math.abs(-dx * box.uy + dy * box.ux) > box.across;
  };
  const seen = new Map([[v, { d: 0, via: [] }]]), open = [v];
  while (open.length) {
    open.sort((a, b) => seen.get(b).d - seen.get(a).d);
    const u = open.pop(), { d, via } = seen.get(u);
    if (u !== v && lands(u)) return [{ x: P[u * 3 + ha], y: P[u * 3 + hb], viaDoors: via }];
    if (d > LANDING_WALK) break;
    for (let k = base.indptr[u]; k < base.indptr[u + 1]; k += 1) {
      const w = base.neighbours[k];
      if (storeyOf[w] !== s || kinds[w] === KIND_LIFT || base.blocked?.[base.edgeIds[k]]) continue;
      const nd = d + base.lengths[base.edgeIds[k]];
      if (seen.has(w) && seen.get(w).d <= nd) continue;
      const passed = leavesPassed(ctx, R, u, w);
      // The graph links a lift to the nearest floor even through its shaft's wall.
      if (u === v && throughWall(ctx, R, v, w, passed)) continue;
      if (!seen.has(w)) open.push(w);
      const doors = passed.flatMap(({ q }) => (graph.doors || []).filter((d) => storeyOf[d.node] === s && (q.item === undefined ? Math.hypot(d.x - q.x, d.y - q.y) < 0.3 : d.itemId === q.item)).map((d) => d.node));
      seen.set(w, { d: nd, via: [...via, ...doors, ...(kinds[w] === KIND_DOOR ? [w] : [])] });
    }
  }
  const sides = new Map(), { ux, uy, along, across } = box || { ux: 1, uy: 0, along: 1, across: 1 };
  for (let u = 0; u < kinds.length; u += 1) {
    if (storeyOf[u] !== s || kinds[u] === KIND_LIFT) continue;
    const d = apart(u, P[v * 3 + ha], P[v * 3 + hb]);
    if (d >= LANDING_REACH) continue;
    const dx = P[u * 3 + ha] - P[v * 3 + ha], dy = P[u * 3 + hb] - P[v * 3 + hb];
    const f = (dx * ux + dy * uy) / along, g = (-dx * uy + dy * ux) / across, side = Math.abs(f) > Math.abs(g) ? Math.sign(f) : 2 * Math.sign(g);
    if (d < (sides.get(side)?.d ?? Infinity) && lands(u)) sides.set(side, { u, d });
  }
  return [...sides.values()].map(({ u }) => ({ x: P[u * 3 + ha], y: P[u * 3 + hb], viaDoors: [], unsure: true }));
}

/**
 * The width (m) of the tread at node v as it is drawn: the long side of the
 * smallest rectangle round it. graph.widths is taken along the tread's main
 * axis, which leans to its diagonal and reads some 2 cm more, enough to make a
 * refuge of a 1.20 m stair; it stands where no tread is found.
 */
function treadWidth(ctx, v) {
  const { graph, up, ha, hb, stairs } = ctx, P = graph.nodes;
  ctx.treads ||= stairPatches(stairs, { up, h0: ha, h1: hb }).patches;
  const x = P[v * 3 + ha], y = P[v * 3 + hb], h = P[v * 3 + up] - (graph.agentHeight || 0);
  const tread = ctx.treads.find((q) => Math.abs(q.h - h) < 0.01 && Math.hypot(q.x - x, q.y - y) < 0.05);
  if (!tread) return graph.widths[v];
  let least = Infinity, width = graph.widths[v];
  for (const t of tread.tris) t.forEach(([ax, ay], k) => {
    const [bx, by] = t[(k + 1) % 3], len = Math.hypot(bx - ax, by - ay);
    if (!(len > 0.01)) return;
    const ux = (bx - ax) / len, uy = (by - ay) / len, s = tread.pts.map(([px, py]) => px * ux + py * uy), r = tread.pts.map(([px, py]) => py * ux - px * uy);
    const long = Math.max(...s) - Math.min(...s), wide = Math.max(...r) - Math.min(...r);
    if (long * wide >= least) return;
    least = long * wide;
    width = Math.max(long, wide);
  });
  return width;
}

/**
 * The clear width (m) of exit group g's stair, as an area of refuge: the
 * narrowest tread of its flights between this floor and the way out, less where
 * the walls and rails drawn beside it stand closer. Null for a stair the graph
 * only assumes, with no treads drawn: its width is not in the model.
 */
export function refugeWidth(ctx, R, s, g) {
  const { graph, base, up, ha, hb } = ctx;
  const P = graph.nodes, { floors, stairPiece } = base, piece = base.groups[g].piece;
  const street = floors[[...base.discharge][0]] ?? floors[0];
  const lo = Math.min(floors[s], street) - 0.5, hi = Math.max(floors[s], street) + 0.5;
  let on = Infinity, any = Infinity, gap = Infinity;
  for (let v = 0; v < stairPiece.length; v += 1) {
    if (stairPiece[v] !== piece || !(graph.widths[v] > 0)) continue;
    if (graph.assumed?.[v]) return null;
    const h = P[v * 3 + up] - (graph.agentHeight || 0);
    const wide = treadWidth(ctx, v);
    any = Math.min(any, wide);
    if (h >= lo && h <= hi) on = Math.min(on, wide);
    if (Math.abs(h - floors[s]) < 0.8) gap = Math.min(gap, besideTread({ graph, base, ha, hb }, R, v));
  }
  const width = Math.min(Number.isFinite(on) ? on : any, gap);
  return Number.isFinite(width) ? width : null;
}

/** The gap (m) between what stands left and right of a tread, seen along the flight; Infinity where the nearest is ahead or behind. */
function besideTread({ graph, base, ha, hb }, R, v) {
  const P = graph.nodes, x = P[v * 3 + ha], y = P[v * 3 + hb];
  const { near, far, width } = gapAt(R, x, y, 1.5) || {};
  if (!far) return Infinity;
  for (let k = base.indptr[v]; k < base.indptr[v + 1]; k += 1) {
    const w = base.neighbours[k];
    if (base.stairPiece[w] !== base.stairPiece[v]) continue;
    const dx = P[w * 3 + ha] - x, dy = P[w * 3 + hb] - y, d = Math.hypot(dx, dy);
    if (d < 0.05) continue;
    return [near, far].every((q) => Math.abs(q[0] * dx + q[1] * dy) < 0.5 * q[2] * d) ? width : Infinity;
  }
  return Infinity;
}

/**
 * Steps inside storey s, which the grid marks as stairs and stops at: the walk
 * over each from the graph, as cell -> [[cell, metres]] (gridField's `links`),
 * or null. `toBody(v)`: the nearest place to node v a body fits.
 */
export function stepLinks({ graph, base, ha, hb }, R, s, toBody) {
  const P = graph.nodes, { storeyOf, interiorStep } = base;
  const onSteps = (v) => storeyOf[v] < 0 && interiorStep[v] === s;
  const links = new Map();
  const place = (v) => {
    const at = toBody(v), near = cellsNear(R, at.x, at.y, 0.75, R.body);
    let best = -1;
    near.offsets.forEach((d, k) => {
      if (best < 0 || d < near.offsets[best]) best = k;
    });
    return best < 0 ? null : { cell: near.cells[best], d: near.offsets[best] + Math.hypot(at.x - P[v * 3 + ha], at.y - P[v * 3 + hb]) };
  };
  for (let v = 0; v < storeyOf.length; v += 1) {
    if (storeyOf[v] !== s) continue;
    // Over the steps only, to each floor node they lead to.
    const seen = new Map([[v, 0]]), open = [v];
    for (let q = 0; q < open.length; q += 1) {
      const u = open[q];
      for (let k = base.indptr[u]; k < base.indptr[u + 1]; k += 1) {
        const w = base.neighbours[k];
        if (base.blocked?.[base.edgeIds[k]] || !(onSteps(w) || (u !== v && storeyOf[w] === s))) continue;
        const d = seen.get(u) + base.lengths[base.edgeIds[k]];
        if (seen.has(w) && seen.get(w) <= d) continue;
        seen.set(w, d);
        if (onSteps(w)) open.push(w);
      }
    }
    if (seen.size < 2) continue;
    const from = place(v);
    if (!from) continue;
    for (const [w, d] of seen) {
      const to = w !== v && storeyOf[w] === s ? place(w) : null;
      if (!to || to.cell === from.cell) continue;
      if (!links.has(from.cell)) links.set(from.cell, []);
      links.get(from.cell).push([to.cell, d + from.d + to.d]);
    }
  }
  return links.size ? links : null;
}
