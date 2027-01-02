/**
 * Floor slabs for the fire grid from IfcSpace bottoms, for a model whose
 * floors are not modelled as slabs: the NIBS Office has two small plates and
 * walks on its spaces' bottoms, as the walking graph reads them (lattice.js).
 * Without a floor the fire grid has nowhere to stand the room contents, and
 * no fire starts (tools/sprinkler-check.mjs found 0 MJ released in every run
 * on that model).
 */

import { coreKind } from "./cores.js";

/**
 * A space named as a void ("open to below"): its bottom is no floor, in the
 * air over the atrium or stair it opens onto. The walkable graph leaves it
 * out (outdoorSpaces.js), the fire grid takes no slab from it, and the room
 * under it is open to its top (sprinklers.js openAtria).
 */
export const VOID_NAME = /\b(open to below|void|luftraum)\b/i;

const BOTTOM_BAND = 0.05;
/**
 * A slab's face this far under or over a room's bottom is its floor (m): screed and finishes lie between. A slab
 * lower than that is under a raised floor, and the fire stands on the room's own (fireSetup.js placeItem's step).
 */
const UNDER = 0.35, OVER = 0.25;
/** Two rooms one over the other meet when the floor of one is this near the top of the other (m). */
const MEETS = 0.05;
const HORIZONTAL = 0.9;
/** A face steeper than this (cosine of 45 degrees) is a side of the space, not floor. */
const STEEPEST = Math.SQRT1_2;
/** The floor over the lowest 5 cm must be this much of the whole for the rest not to be read. */
const WHOLE = 0.98;

/**
 * The floor of a space that is not level: a stage, a sunken door niche, a
 * ramp. Its faces that lie lowest over their own place in plan, whichever way
 * the exporter wound them, so a step or a slope is read and a ceiling is not.
 * Null when the lowest 5 cm (`bandArea` m² of them) are the whole floor, as
 * in most rooms, and on a mesh that is not closed, where the lowest face may
 * be a ceiling: those keep the reading they have.
 *
 * @param {Array<{positions, indices}>} meshes  one space's meshes
 * @returns {{tris: number[], heights: number[], from: Array<{mesh, t: number}>, floor: number, area: number}|null}
 *   tris: plan triangles, six numbers each; heights: their three corners'
 *   heights; from: the mesh and first index of each; floor: the level most of the flat floor lies at
 */
export function unevenFloor(meshes, up, bandArea) {
  const [h0, h1] = [0, 1, 2].filter((c) => c !== up);
  const faces = [];
  let projected = 0;
  for (const m of meshes) {
    const p = m?.positions, ix = m?.indices;
    if (!p || !ix) continue;
    for (let t = 0; t + 2 < ix.length; t += 3) {
      const a = ix[t] * 3, b = ix[t + 1] * 3, c = ix[t + 2] * 3;
      if (a + 2 >= p.length || b + 2 >= p.length || c + 2 >= p.length) continue;
      const T = [p[a + h0], p[a + h1], p[b + h0], p[b + h1], p[c + h0], p[c + h1]];
      const z = [p[a + up], p[b + up], p[c + up]];
      const area = Math.abs((T[2] - T[0]) * (T[5] - T[1]) - (T[4] - T[0]) * (T[3] - T[1])) / 2;
      if (area < 1e-9) continue;
      const e1 = [p[b] - p[a], p[b + 1] - p[a + 1], p[b + 2] - p[a + 2]];
      const e2 = [p[c] - p[a], p[c + 1] - p[a + 1], p[c + 2] - p[a + 2]];
      const whole = Math.hypot(e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]) / 2;
      projected += area;
      faces.push({ T, z, low: Math.min(...z), area, flat: area / whole, mesh: m, t });
    }
  }
  // A closed space shows each place twice, from below and from above.
  if (bandArea >= (WHOLE * projected) / 2) return null;
  const at = (f, x, y) => {
    const [ax, ay, bx, by, cx, cy] = f.T;
    const d = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy);
    const u = ((by - cy) * (x - cx) + (cx - bx) * (y - cy)) / d, v = ((cy - ay) * (x - cx) + (ax - cx) * (y - cy)) / d;
    return u < -1e-9 || v < -1e-9 || u + v > 1 + 1e-9 ? Infinity : u * f.z[0] + v * f.z[1] + (1 - u - v) * f.z[2];
  };
  const tris = [], heights = [], from = [], levels = new Map(), taken = new Set();
  let area = 0;
  // From the lowest up, so a face looks only at those that can lie under it.
  const rising = faces.slice().sort((f, g) => f.low - g.low);
  const covered = (f, x, y, z) => {
    for (const g of rising) {
      if (g.low >= z - 1e-3) return false;
      if (g !== f && at(g, x, y) < z - 1e-3) return true;
    }
    return false;
  };
  for (const f of faces) {
    if (f.flat < STEEPEST) continue;
    const x = (f.T[0] + f.T[2] + f.T[4]) / 3, y = (f.T[1] + f.T[3] + f.T[5]) / 3, z = (f.z[0] + f.z[1] + f.z[2]) / 3;
    if (covered(f, x, y, z)) continue;
    // A bottom drawn on both sides counts once.
    const key = [[0, 1, 0], [2, 3, 1], [4, 5, 2]].map(([i, j, k]) => `${Math.round(f.T[i] * 1000)},${Math.round(f.T[j] * 1000)},${Math.round(f.z[k] * 1000)}`).sort().join("|");
    if (taken.has(key)) continue;
    taken.add(key);
    tris.push(...f.T);
    heights.push(...f.z);
    from.push({ mesh: f.mesh, t: f.t });
    area += f.area;
    if (Math.max(...f.z) - Math.min(...f.z) > BOTTOM_BAND) continue;
    const k = Math.round(z / BOTTOM_BAND);
    const level = levels.get(k) || { area: 0, sum: 0 };
    level.area += f.area;
    level.sum += f.area * z;
    levels.set(k, level);
  }
  if (bandArea >= WHOLE * area || projected < 2 * WHOLE * area) return null;
  let main = null;
  for (const l of levels.values()) if (!main || l.area > main.area) main = l;
  return { tris, heights, from, area, floor: main ? main.sum / main.area : Math.min(...heights) };
}

/** The height at plan point (x, y) of floor triangles T (six numbers each; `heights`: three each), or null off them. */
export function floorHeightAt(T, heights, x, y) {
  for (let k = 0; k < T.length; k += 6) {
    const ax = T[k], ay = T[k + 1], bx = T[k + 2], by = T[k + 3], cx = T[k + 4], cy = T[k + 5];
    const d = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy);
    if (Math.abs(d) < 1e-12) continue;
    const u = ((by - cy) * (x - cx) + (cx - bx) * (y - cy)) / d, v = ((cy - ay) * (x - cx) + (ax - cx) * (y - cy)) / d;
    if (u < -1e-9 || v < -1e-9 || u + v > 1 + 1e-9) continue;
    return u * heights[k / 2] + v * heights[k / 2 + 1] + (1 - u - v) * heights[k / 2 + 2];
  }
  return null;
}

/** The horizontal faces at a space's bottom, one facing only (down, else up), as vertex offsets. */
function bottomFaces(p, ix, up) {
  let lo = Infinity;
  for (let o = up; o < p.length; o += 3) lo = Math.min(lo, p[o]);
  const down = [], upward = [];
  for (let t = 0; t + 2 < ix.length; t += 3) {
    const a = ix[t] * 3, b = ix[t + 1] * 3, c = ix[t + 2] * 3;
    if (Math.max(p[a + up], p[b + up], p[c + up]) > lo + BOTTOM_BAND) continue;
    const e1 = [p[b] - p[a], p[b + 1] - p[a + 1], p[b + 2] - p[a + 2]];
    const e2 = [p[c] - p[a], p[c + 1] - p[a + 1], p[c + 2] - p[a + 2]];
    const n = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
    const mag = Math.hypot(n[0], n[1], n[2]);
    if (mag < 1e-12 || Math.abs(n[up] / mag) < HORIZONTAL) continue;
    (n[up] < 0 ? down : upward).push([a, b, c, mag / 2]);
  }
  const band = down.length ? down : upward;
  const uneven = unevenFloor([{ positions: p, indices: ix }], up, band.reduce((s, f) => s + f[3], 0));
  if (!uneven) return band;
  return uneven.from.map(({ t }) => {
    const [a, b, c] = [ix[t] * 3, ix[t + 1] * 3, ix[t + 2] * 3];
    const e1 = [p[b] - p[a], p[b + 1] - p[a + 1], p[b + 2] - p[a + 2]], e2 = [p[c] - p[a], p[c + 1] - p[a + 1], p[c + 2] - p[a + 2]];
    return [a, b, c, Math.hypot(e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]) / 2];
  });
}

/** Plan area of meshes' horizontal faces (m²), halved: a slab has a top and a bottom. */
function slabArea(meshes, up) {
  let area = 0;
  for (const m of meshes || []) {
    const p = m?.positions, ix = m?.indices;
    if (!p || !ix) continue;
    for (let t = 0; t + 2 < ix.length; t += 3) {
      const a = ix[t] * 3, b = ix[t + 1] * 3, c = ix[t + 2] * 3;
      const e1 = [p[b] - p[a], p[b + 1] - p[a + 1], p[b + 2] - p[a + 2]];
      const e2 = [p[c] - p[a], p[c + 1] - p[a + 1], p[c + 2] - p[a + 2]];
      const n = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
      const mag = Math.hypot(n[0], n[1], n[2]);
      if (mag > 1e-12 && Math.abs(n[up] / mag) >= HORIZONTAL) area += mag / 2;
    }
  }
  return area / 2;
}

/**
 * Whether a model's slabs cover less than half the floor its spaces stand on:
 * then the fire grid takes the spaces' bottoms as its floor (floorsFromSpaces).
 */
export function slabsMissing(floors, spaces, { upAxis = "y" } = {}) {
  const up = "xyz".indexOf(upAxis);
  let spaceArea = 0;
  for (const m of spaces || []) if (m?.positions && m?.indices) for (const f of bottomFaces(m.positions, m.indices, up)) spaceArea += f[3];
  return spaceArea > 0 && slabArea(floors, up) < 0.5 * spaceArea;
}

/**
 * The rooms with no slab under them in a model whose slabs as a whole are
 * there (slabsMissing is false): common where the structural slabs are in
 * another file. A fire in one was lit on the roof over it. A room is bare when
 * slabs, landings or roofs lie under less than half of it.
 *
 * Left out, as a slab would seal them: voids, and stairs, lifts and escalators,
 * by name or by a stair that passes through the room's floor; and a room that
 * meets the one under it with nothing between over half of it or more, which
 * may be the upper part of a hall: a floor made up there kept the smoke below. The caller
 * leaves out the spaces the walking graph does (outdoorSpaces.js: roofs drawn
 * as rooms, service shafts, attics).
 *
 * @param {Array} spaces   space meshes {itemId, positions, indices}
 * @param {Array} solids   the slabs, roofs and stairs
 * @param {object} opts    names: Map of space id -> name; stairs: the stair meshes; upAxis
 * @returns {Array} the bare rooms' meshes, for floorsFromSpaces
 */
export function roomsWithoutSlab(spaces, solids, { names = new Map(), stairs = [], upAxis = "y" } = {}) {
  const up = "xyz".indexOf(upAxis), [h0, h1] = [0, 1, 2].filter((d) => d !== up);
  const boxOf = (p) => {
    const b = [Infinity, -Infinity, Infinity, -Infinity, Infinity, -Infinity];
    for (let o = 0; o + 2 < p.length; o += 3) {
      [p[o + h0], p[o + h1], p[o + up]].forEach((x, q) => {
        if (x < b[2 * q]) b[2 * q] = x;
        if (x > b[2 * q + 1]) b[2 * q + 1] = x;
      });
    }
    return b;
  };
  const rooms = (spaces || [])
    .filter((m) => m?.positions?.length && m.indices?.length)
    .filter((m) => {
      const name = names.get(m.itemId) || "";
      return !VOID_NAME.test(name) && !coreKind({ type: "IFCSPACE", name });
    })
    .map((mesh) => ({ mesh, faces: bottomFaces(mesh.positions, mesh.indices, up), b: boxOf(mesh.positions) }))
    .filter((r) => r.faces.length);
  if (!rooms.length) return [];
  const flights = (stairs || []).filter((m) => m?.positions?.length).map((m) => boxOf(m.positions));
  const faces = facesByPlan(solids, h0, h1, up);
  return rooms.filter(({ mesh, faces: bottom, b: [x0, x1, z0, z1, lo] }) => {
    const p = mesh.positions;
    if (flights.some((f) => f[0] < x1 && f[1] > x0 && f[2] < z1 && f[3] > z0 && f[4] < lo - 0.5 && f[5] > lo - 0.1)) return false;
    const under = rooms.filter((r) => r.mesh !== mesh && Math.abs(r.b[5] - lo) < MEETS && r.b[0] < x1 && r.b[1] > x0 && r.b[2] < z1 && r.b[3] > z0);
    const tops = under.length ? facesByPlan(under.map((r) => r.mesh), h0, h1, up) : null;
    let area = 0, held = 0, open = 0;
    for (const [a, b, c, size] of bottom) {
      // The middles of the triangle's k x k equal parts, those pointing its way and those between them.
      const k = Math.min(12, Math.max(2, Math.ceil(Math.sqrt(size) / 0.75)));
      for (let q = 0; q < 2 * k * k; q += 1) {
        const u = Math.floor(q / 2) % k, v = Math.floor(q / (2 * k)), third = (1 + (q % 2)) / 3;
        if (u + v + (q % 2) >= k) continue;
        const r = (u + third) / k, s = (v + third) / k;
        const [x, z, y] = [h0, h1, up].map((d) => p[a + d] + r * (p[b + d] - p[a + d]) + s * (p[c + d] - p[a + d]));
        area += size / (k * k);
        if (faces(x, z, y - UNDER, y + OVER)) held += size / (k * k);
        else if (tops?.(x, z, y - MEETS, y + MEETS)) open += size / (k * k);
      }
    }
    return held < 0.5 * area && open < 0.5 * area;
  }).map((r) => r.mesh);
}

/** Whether any mesh has a face, not upright, over or under a plan point between two heights: (x, z, from, to). */
function facesByPlan(meshes, h0, h1, up, cell = 2) {
  const cells = new Map();
  const key = (i, j) => i * 1048576 + j;
  for (const { positions: P, indices: I } of (meshes || []).filter((m) => m?.positions && m.indices)) {
    for (let t = 0; t + 2 < I.length; t += 3) {
      const [a, b, c] = [I[t] * 3, I[t + 1] * 3, I[t + 2] * 3];
      const ax = P[a + h0], az = P[a + h1], bx = P[b + h0], bz = P[b + h1], cx = P[c + h0], cz = P[c + h1];
      const det = (bx - ax) * (cz - az) - (cx - ax) * (bz - az);
      if (!(Math.abs(det) > 1e-9)) continue;
      const face = [ax, az, bx, bz, cx, cz, P[a + up], P[b + up], P[c + up], det];
      const j0 = Math.floor(Math.min(az, bz, cz) / cell), j1 = Math.floor(Math.max(az, bz, cz) / cell);
      for (let i = Math.floor(Math.min(ax, bx, cx) / cell); i <= Math.floor(Math.max(ax, bx, cx) / cell); i += 1) {
        for (let j = j0; j <= j1; j += 1) {
          const list = cells.get(key(i, j));
          if (list) list.push(face);
          else cells.set(key(i, j), [face]);
        }
      }
    }
  }
  return (x, z, from, to) => (cells.get(key(Math.floor(x / cell), Math.floor(z / cell))) || []).some(([ax, az, bx, bz, cx, cz, ya, yb, yc, det]) => {
    const u = ((x - ax) * (cz - az) - (cx - ax) * (z - az)) / det, v = ((bx - ax) * (z - az) - (x - ax) * (bz - az)) / det;
    if (u < 0 || v < 0 || u + v > 1) return false;
    const y = ya + u * (yb - ya) + v * (yc - ya);
    return y > from && y < to;
  });
}

/**
 * Each space's bottom faces extruded `thickness` m down, closed (top, bottom
 * and sides), one mesh per space, in the spaces' frame.
 */
export function floorsFromSpaces(spaces, { upAxis = "y", thickness = 0.3 } = {}) {
  const up = "xyz".indexOf(upAxis);
  const out = [];
  for (const mesh of spaces || []) {
    const p = mesh?.positions, ix = mesh?.indices;
    if (!p || !ix) continue;
    const positions = [], indices = [];
    for (const [a, b, c] of bottomFaces(p, ix, up)) {
      const base = positions.length / 3;
      for (const v of [a, b, c]) positions.push(p[v], p[v + 1], p[v + 2]);
      for (const v of [a, b, c]) {
        const q = [p[v], p[v + 1], p[v + 2]];
        q[up] -= thickness;
        positions.push(q[0], q[1], q[2]);
      }
      indices.push(base, base + 1, base + 2, base + 5, base + 4, base + 3);
      for (let e = 0; e < 3; e += 1) {
        const i = e, j = (e + 1) % 3;
        indices.push(base + i, base + 3 + i, base + 3 + j, base + i, base + 3 + j, base + j);
      }
    }
    if (indices.length) out.push({ itemId: mesh.itemId, positions: Float32Array.from(positions), indices: Uint32Array.from(indices) });
  }
  return out;
}
